"""Opt-in photo analysis. Checkpoints must already exist on disk."""
import base64
import io
import json
import logging
import os
import threading
import warnings
from decimal import Decimal
from functools import cached_property
from math import ceil, floor
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.catalog import ACTIVE_CLASSES
from backend.database.store import DomainError

PIL_OPEN = Image.open
CONFIG = json.loads(Path(__file__).with_name('dino_clip_config.json').read_text(encoding='utf-8'))
TRIAL_CONFIG = {**CONFIG, 'box_threshold': 0.15, 'max_area_ratio': 0.30, 'nms_iou': 0.55}
STAFF_REVIEW_CONFIDENCE = 0.20
CAMERA_ALTERNATIVE_MIN_PROBABILITY = 0.45
CAMERA_DETECTOR_SIZE = {'shortest_edge': 640, 'longest_edge': 1067}
CAMERA_VIEW_THRESHOLD = 0.80
CLASS_IDS = {name: index for index, name in enumerate((
    'bagel', 'croissant', 'custardcreambread', 'pizzabread', 'redbeanbread',
    'saltbread', 'soboro', 'whitebread', 'chocolatemuffin',
))}
CLASS_ALIASES = {'chocolate_muffin': 'chocolatemuffin'}


def photo_clip_configuration():
    catalog_path = Path(__file__).resolve().parents[2] / 'data/bread20_preparation/classes.json'
    classes = json.loads(catalog_path.read_text(encoding='utf-8-sig'))['classes']
    class_ids = {row['name'].replace('_', ''): row['class_id'] for row in classes}
    prompts = {**CONFIG['clip_prompt_sets'], **CONFIG['clip_extra_prompt_sets']}
    if set(prompts) != set(class_ids) or sorted(class_ids.values()) != list(range(20)):
        raise ValueError('Photo CLIP prompts must match the 20-class catalog.')
    return prompts, class_ids


def filter_detection_boxes(boxes, scores, width, height, nms, counts=None, *, config=CONFIG):
    boxes = boxes.clone()
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    box_width = boxes[:, 2] - boxes[:, 0]
    box_height = boxes[:, 3] - boxes[:, 1]
    area = box_width * box_height
    valid = (box_width > 0) & (box_height > 0)
    valid &= area <= width * height * config['max_area_ratio']
    boxes, scores, area = boxes[valid], scores[valid], area[valid]
    if counts is not None:
        counts.update(after_max_area=len(boxes), after_nms=0, after_relative_area=0)
    if not len(boxes):
        return boxes, scores
    keep = nms(boxes, scores, config['nms_iou'])
    if counts is not None:
        counts['after_nms'] = len(keep)
    area = area[keep]
    # quantile interpolates the two central values for an even number of boxes.
    keep = keep[area >= area.quantile(0.5) * config['min_relative_area']]
    if counts is not None:
        counts['after_relative_area'] = len(keep)
    return boxes[keep], scores[keep]


def _closeup_count(boxes, scores, normal, confidence, indices, area, nms):
    """Recover only clear close-ups. Keep the original detections when the layout is ambiguous."""
    from torchvision.ops import box_iou

    # Require multiple aligned proposals for every whole item, even if NMS
    # suppressed the supporting proposals. These are not independent votes.
    whole = indices[nms(boxes[indices], scores[indices], 0.40)]
    if len(whole) not in (1, 2) or len(whole) == len(normal):
        return None
    overlap = box_iou(boxes[whole], boxes[scores >= 0.25])
    if ((overlap >= 0.85).sum(dim=1) < 2).any():
        return None

    def coverage(outer, inner):
        start = inner[:, :2].maximum(outer[:2])
        end = inner[:, 2:].minimum(outer[2:])
        return (end - start).clamp(min=0).prod(dim=1) / (inner[:, 2:] - inner[:, :2]).prod(dim=1)

    if len(whole) == 2:
        # One visible fragment can hide a peer that exceeded the tray area limit.
        # Reject a plate enclosing a bun or two boxes describing the same bun.
        left, right = boxes[whole]
        sizes = area[whole]
        if (len(normal) != 1 or sizes.min() < 0.65 * sizes.max()
                or box_iou(left[None], right[None]).item() > 0.20
                or sum(coverage(b, normal).item() >= 0.90 for b in (left, right)) != 1):
            return None
    else:
        # A muffin top, wrapper and topping can all overlap. Do not collapse
        # separate objects or two confidently detected products into one.
        strongest = confidence.argmax()
        if (scores[whole[0]] < 0.40 or scores[whole[0]] <= confidence[strongest]
                or (confidence >= 0.30).sum() != 1
                or (coverage(boxes[whole[0]], normal) < 0.90).any()
                or (coverage(normal[strongest], normal) < 0.20).any()):
            return None
    return boxes[whole], scores[whole]


def _restore_whole_boxes(boxes, scores, normal, confidence, width, height, area_limit, nms):
    """Replace a partial view only when a stronger box describes the same single item."""
    candidates = boxes.clone()
    candidates[:, 0::2].clamp_(0, width)
    candidates[:, 1::2].clamp_(0, height)
    sides = candidates[:, 2:] - candidates[:, :2]
    area = sides.prod(dim=1)
    frame = width * height
    eligible = (sides > 0).all(dim=1) & (area > area_limit * frame) & (area <= 0.40 * frame) & (scores >= 0.30)
    if not eligible.any():
        return normal, confidence

    restored, values = normal.clone(), confidence.clone()
    indices = eligible.nonzero().flatten()
    closeup = _closeup_count(candidates, scores, normal, confidence, indices, area, nms)
    if closeup is not None:
        return closeup
    for i in indices[scores[indices].argsort(descending=True)]:
        outer = candidates[i]
        # Compare against all remaining boxes, including earlier replacements.
        start = restored[:, :2].maximum(outer[:2])
        end = restored[:, 2:].minimum(outer[2:])
        overlap = (end - start).clamp(min=0)
        covered = overlap.prod(dim=1) / (restored[:, 2:] - restored[:, :2]).prod(dim=1)
        if (covered > 0.20).sum() != 1:
            continue
        idx = covered.argmax()
        # A fragment must span both dimensions, not just a thin edge or a tiny detail.
        if covered[idx] >= 0.90 and (overlap[idx] >= sides[i] * 0.40).all() and scores[i] > values[idx]:
            restored[idx], values[idx] = outer, scores[i]
    return restored, values


def camera_detection_boxes(boxes, scores, width, height, nms, counts, *, config=CONFIG):
    """Recover whole items discarded by the tray area limit, without another DINO pass."""
    normal, confidence = filter_detection_boxes(boxes, scores, width, height, nms, counts, config=config)

    def area_ratio(box):
        return float((box[2] - box[0]) * (box[3] - box[1])) / (width * height)

    if len(normal) > 1 or (len(normal) and area_ratio(normal[0]) >= 0.05):
        restored, values = _restore_whole_boxes(
            boxes, scores, normal, confidence, width, height, config['max_area_ratio'], nms,
        )
        if len(restored) != len(normal):
            counts['count_review_boxes'] = len(restored)
        return restored, values
    expanded_counts = {}
    large, values = filter_detection_boxes(
        boxes, scores, width, height, nms, expanded_counts, config={**config, 'max_area_ratio': 0.75},
    )
    if (len(large) == 1 and area_ratio(large[0]) > config['max_area_ratio']
            and values[0] >= 0.30 and (not len(normal) or values[0] > confidence[0])):
        counts.update(expanded_counts)
        return large, values
    return normal, confidence


def clip_class_vectors(text_features, group_sizes):
    import torch
    from torch.nn.functional import normalize

    normalized = normalize(text_features, dim=-1)
    means = torch.stack([group.mean(dim=0) for group in normalized.split(group_sizes, dim=0)])
    return normalize(means, dim=-1)


def clip_relative_scores(image_features, class_vectors, logit_scale):
    from torch.nn.functional import normalize

    cosine = normalize(image_features, dim=-1) @ class_vectors.T
    return (cosine * logit_scale.exp()).softmax(dim=-1)


def _context_crop(image, box):
    # A square avoids CLIP's center crop cutting off the sides of a wide pastry.
    left, top, right, bottom = box
    side = ceil(1.5 * max(right - left, bottom - top))
    x, y = round((left + right - side) / 2), round((top + bottom - side) / 2)
    # Bound temporary images even for very wide, high-resolution inputs.
    edge = min(side, 1024)
    return image.transform((edge, edge), Image.Transform.EXTENT, (x, y, x + side, y + side),
                           resample=Image.Resampling.BILINEAR, fillcolor=(128, 128, 128))


def _review_nested_fragments(detections):
    """Keep one whole product when a much smaller box repeats the same item inside it."""
    def contains(parent, child):
        left, top, right, bottom = parent['box']
        x1, y1, x2, y2 = child['box']
        return left <= x1 and top <= y1 and x2 <= right and y2 <= bottom

    def area(item):
        x1, y1, x2, y2 = item['box']
        return (x2 - x1) * (y2 - y1)

    fragments = set()
    for parent in detections:
        if parent['needs_review'] or parent['product_id'] is None:
            continue
        inside = [d for d in detections if d is not parent and contains(parent, d)]
        if len(inside) != 1:
            continue
        child = inside[0]
        if (child['product_id'] == parent['product_id'] and not child['needs_review']
                and not child.get('camera_alternative') and not child.get('camera_view_changed')
                and area(child) <= 0.40 * area(parent) and child['confidence'] < 0.90 * parent['confidence']
                and not any(contains(d, child) for d in detections if d is not parent and d is not child)):
            parent['camera_count_review'] = True
            fragments.add(child['detection_id'])
    return [d for d in detections if d['detection_id'] not in fragments]


class DinoClip:
    def __init__(self, runner_factory=None, *, clip_prompt_sets=None, class_ids=None):
        self.runner_factory = runner_factory or self._load
        self.clip_prompt_sets = clip_prompt_sets
        self.class_ids = CLASS_IDS if class_ids is None else class_ids
        self.runner = None
        self.lock = threading.Lock()

    def _load(self):
        paths = [os.getenv(key) for key in ('BAKERY_DINO_CHECKPOINT', 'BAKERY_CLIP_CHECKPOINT')]
        if not all(path and Path(path).is_dir() for path in paths):
            raise DomainError(503, 'dino_clip_unavailable', '사진 분석용 로컬 모델 폴더를 먼저 설정하세요.')
        return LocalRunner(*paths, clip_prompt_sets=self.clip_prompt_sets, class_ids=self.class_ids)

    def analyze(self, content, products, *, trial=False, camera=False):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with PIL_OPEN(io.BytesIO(content)) as source:
                    if source.format not in ('JPEG', 'PNG'):
                        raise DomainError(415, 'unsupported_image', 'JPG 또는 PNG 이미지를 사용하세요.')
                    if source.width * source.height > 20_000_000:
                        raise DomainError(413, 'image_too_large', '이미지는 최대 2천만 픽셀입니다.')
                    image = ImageOps.exif_transpose(source).convert('RGB')
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise DomainError(422, 'invalid_image', '읽을 수 없는 이미지입니다.') from None
        if not self.lock.acquire(blocking=False):
            raise DomainError(429, 'dino_clip_busy', '이전 사진을 분석 중입니다. 잠시 후 다시 시도하세요.')
        try:
            import psutil

            process = psutil.Process()
            before = process.memory_info().rss
            load_ms = None
            if self.runner is None:
                started = perf_counter()
                self.runner = self.runner_factory()
                load_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            options = {'trial': True} if trial else {}
            if camera:
                options['camera'] = True
            predictions = self.runner(image, **options)
            suggestions = getattr(self.runner, 'camera_suggestions', None) if camera else None
            changed_views = getattr(self.runner, 'camera_view_changes', ()) if camera else ()
            variant_hints = getattr(self.runner, 'camera_variant_hints', {}) if camera and not trial else {}
            inference_ms = (perf_counter() - started) * 1000
            stage_counts = getattr(self.runner, 'stage_counts', None)
            after = process.memory_info().rss
        except DomainError:
            raise
        except Exception:
            logging.getLogger(__name__).exception('DINO + CLIP photo analysis failed')
            raise DomainError(503, 'dino_clip_unavailable', '사진 분석을 실행할 수 없습니다. 로컬 모델과 Python 환경을 확인하세요.') from None
        finally:
            self.lock.release()

        catalog = {product['class_id']: product for product in products}
        notices = []
        if camera and predictions and suggestions is None:
            notices.append('카메라 보조 분류기를 사용할 수 없어 기본 정밀 인식 결과만 표시합니다.')
        detections = []
        for index, (box, score, first, second) in enumerate(predictions, 1):
            first_name, first_score = first
            second_name, second_score = second
            gap = float(Decimal(str(first_score)) - Decimal(str(second_score)))
            first_name = CLASS_ALIASES.get(first_name, first_name)
            second_name = CLASS_ALIASES.get(second_name, second_name)
            class_id = self.class_ids.get(first_name)
            product = catalog.get(class_id)
            second_product = catalog.get(self.class_ids.get(second_name))
            staff_review = trial and score < STAFF_REVIEW_CONFIDENCE
            # A large recovered box can include the plate or wrapper. A wide
            # margin between two weak guesses is not enough to preselect it.
            uncertain_closeup = (
                camera and not trial and first_score < CAMERA_VIEW_THRESHOLD
                and (box[2] - box[0]) * (box[3] - box[1]) > image.width * image.height * CONFIG['max_area_ratio']
            )
            detection = dict(
                detection_id=index, box=box, confidence=score,
                class_id=class_id if product else None, product_id=product['id'] if product else None,
                name=product['name'] if product else '미확인 상품',
                unit_price=product['price'] if product else None,
                predicted_class=first_name if product else None, clip_relative_score=first_score,
                second_class=second_name if second_product else None,
                second_relative_score=second_score if second_product else None,
                score_gap=gap, needs_review=product is None or uncertain_closeup or (
                    staff_review if trial else gap < CONFIG['score_gap_review_threshold']
                ),
            )
            if trial:
                detection['staff_review_required'] = staff_review
            if index - 1 in changed_views:
                detection['camera_view_changed'] = True
            if camera and not trial and stage_counts and stage_counts.get('count_review_boxes'):
                detection['camera_count_review'] = True
            if suggestions:
                other_id, probability = suggestions[index - 1]
                other = catalog.get(other_id)
                if (other and other_id in ACTIVE_CLASSES and other_id != class_id
                        and probability >= CAMERA_ALTERNATIVE_MIN_PROBABILITY):
                    detection['camera_alternative'] = dict(
                        class_id=other_id, product_id=other['id'], name=other['name'], probability=probability,
                    )
            if detection['needs_review'] and 'camera_alternative' not in detection and index - 1 in variant_hints:
                hint, relative_score = variant_hints[index - 1]
                other_id = self.class_ids.get(hint)
                other = catalog.get(other_id)
                if other and other_id in ACTIVE_CLASSES and other_id != class_id:
                    detection['camera_alternative'] = dict(
                        class_id=other_id, product_id=other['id'], name=other['name'],
                        source='context', relative_score=relative_score,
                    )
            detections.append(detection)
        if camera and not trial and min(image.size) >= CAMERA_DETECTOR_SIZE['shortest_edge']:
            detections = _review_nested_fragments(detections)
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=92)
        return dict(
            engine='dino_clip', image='data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode(),
            width=image.width, height=image.height, detections=detections, warnings=notices, items=[],
            stage_counts=stage_counts,
            **({'trial': True} if trial else {}),
            metrics=dict(model_load_ms=load_ms, inference_ms=inference_ms,
                         process_rss_before_bytes=before, process_rss_after_bytes=after),
        )


class LocalRunner:
    """Transformers 4.50 interface, with experimental postprocessing."""
    def __init__(self, dino_path, clip_path, *, clip_prompt_sets=None, class_ids=None):
        import torch
        from torchvision.ops import nms
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPProcessor

        self.torch, self.nms = torch, nms
        options = dict(local_files_only=True)
        weights = dict(**options, use_safetensors=True)
        self.dino_processor = AutoProcessor.from_pretrained(dino_path, **options)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino_path, **weights).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(clip_path, **options)
        clip_safetensors = (Path(clip_path) / 'model.safetensors').is_file()
        if not clip_safetensors and tuple(int(x) for x in torch.__version__.split('.')[:2]) < (2, 6):
            raise RuntimeError('Loading CLIP pytorch_model.bin requires PyTorch 2.6 or later.')
        self.clip = CLIPModel.from_pretrained(
            clip_path, **options, use_safetensors=clip_safetensors, weights_only=True,
        ).eval()
        groups = CONFIG['clip_prompt_sets'] if clip_prompt_sets is None else clip_prompt_sets
        self.classes = list(groups)
        self.class_ids = CLASS_IDS if class_ids is None else class_ids
        prompts = [prompt for group in groups.values() for prompt in group]
        self.group_sizes = [len(group) for group in groups.values()]
        text = self.clip_processor(text=prompts, padding=True, return_tensors='pt')
        with torch.inference_mode():
            self.class_vectors = clip_class_vectors(self.clip.get_text_features(**text), self.group_sizes)

    @cached_property
    def camera_class_vectors(self):
        return self._override_vectors(self.class_vectors, CONFIG['camera_prompt_sets'])

    @cached_property
    def camera_variant_vectors(self):
        return self._override_vectors(self.camera_class_vectors, CONFIG['camera_variant_prompt_sets'])

    def _override_vectors(self, base, overrides):
        # Preserve the catalog order and reuse unchanged text embeddings.
        indices = [i for i, name in enumerate(self.classes) if name in overrides]
        if not indices:
            return base
        groups = [overrides[self.classes[i]] for i in indices]
        prompts = [prompt for group in groups for prompt in group]
        text = self.clip_processor(text=prompts, padding=True, return_tensors='pt')
        with self.torch.inference_mode():
            vectors = base.clone()
            vectors[indices] = clip_class_vectors(self.clip.get_text_features(**text), [len(g) for g in groups])
        return vectors

    @cached_property
    def camera_advisor(self):
        try:
            from backend.services.camera_advisor import load_advisor
            return load_advisor()
        except Exception:
            return None

    def _check_camera_views(self, image, boxes, relative, start, local_features):
        # A second CLIP pass for uncertain crops only. Keep the local score when
        # the wider view is ambiguous, unavailable for sale, or agrees.
        best, labels = relative.max(dim=1)
        indices = (best < CAMERA_VIEW_THRESHOLD).nonzero().flatten().tolist()
        if not indices:
            return
        crops = [_context_crop(image, boxes[i]) for i in indices]
        pixels = self.clip_processor(images=crops, return_tensors='pt')
        features = self.clip.get_image_features(**pixels)
        context = clip_relative_scores(features, self.camera_class_vectors, self.clip.logit_scale)
        for i, scores in zip(indices, context, strict=True):
            value, label = scores.max(dim=0)
            if (value < CAMERA_VIEW_THRESHOLD or label == labels[i]
                    or self.class_ids.get(self.classes[label.item()]) not in ACTIVE_CLASSES):
                continue
            combined = (relative[i] + scores) / 2
            if combined.argmax() == label:
                relative[i] = combined
                self.camera_view_changes.add(start + i)

        # Compare alternate appearances using the same two image embeddings.
        # One supporting view alone can only generate a hint for manual review.
        variants = CONFIG['camera_variant_prompt_sets']
        if not any(name in variants for name in self.classes):
            return
        vectors = self.camera_variant_vectors
        wider = clip_relative_scores(features, vectors, self.clip.logit_scale)
        nearby = clip_relative_scores(local_features[indices], vectors, self.clip.logit_scale)
        for i, close, wide in zip(indices, nearby, wider, strict=True):
            value, label = wide.max(dim=0)
            name = self.classes[label.item()]
            if (value < CAMERA_VIEW_THRESHOLD or name not in variants
                    or self.class_ids.get(name) not in ACTIVE_CLASSES or start + i in self.camera_view_changes):
                continue
            if close.argmax() != label:
                self.camera_variant_hints[start + i] = (name, float(value))
            elif label != labels[i]:
                relative[i] = (close + wide) / 2
                self.camera_view_changes.add(start + i)

    def _camera_predictions(self, batches):
        # Reuse CLIP's crop features in detection order. A failed optional model
        # must not shift alternatives to another box or discard the base result.
        if not batches or self.camera_advisor is None:
            return None
        try:
            features = batches[0] if len(batches) == 1 else self.torch.cat(batches, dim=0)
            predictions = self.camera_advisor.predict(features)
            if len(predictions) != len(features):
                return None
            checked = []
            for class_id, probability in predictions:
                if (not isinstance(class_id, Integral) or isinstance(class_id, bool)
                        or not isinstance(probability, Real) or isinstance(probability, bool)
                        or not 0 <= probability <= 1):
                    return None
                checked.append((int(class_id), float(probability)))
            return checked
        except Exception:
            return None

    def __call__(self, image, *, trial=False, camera=False):
        config = TRIAL_CONFIG if trial else CONFIG
        # Keep small frames, uploads and trial runs on the original pipeline.
        use_camera_profile = camera and not trial and min(image.size) >= CAMERA_DETECTOR_SIZE['shortest_edge']
        resize = {'size': CAMERA_DETECTOR_SIZE} if use_camera_profile else {}
        self.camera_suggestions = None
        self.camera_view_changes = set()
        self.camera_variant_hints = {}
        batches = []
        with self.torch.inference_mode():
            inputs = self.dino_processor(images=image, text=config['dino_prompt'], return_tensors='pt', **resize)
            found = self.dino_processor.post_process_grounded_object_detection(
                self.dino(**inputs), inputs.input_ids, box_threshold=config['box_threshold'],
                text_threshold=config['text_threshold'], target_sizes=[(image.height, image.width)],
            )[0]
            self.stage_counts = {'dino_after_thresholds': len(found['boxes'])}
            filter_boxes = camera_detection_boxes if use_camera_profile else filter_detection_boxes
            boxes, scores = filter_boxes(
                found['boxes'], found['scores'], image.width, image.height, self.nms,
                counts=self.stage_counts, config=config,
            )
            coords = boxes.tolist()
            detections = []
            for start in range(0, len(coords), 16):
                crops = [image.crop((floor(x1), floor(y1), ceil(x2), ceil(y2)))
                         for x1, y1, x2, y2 in coords[start:start + 16]]
                pixels = self.clip_processor(images=crops, return_tensors='pt')
                features = self.clip.get_image_features(**pixels)
                if camera:
                    batches.append(features)
                vectors = self.camera_class_vectors if use_camera_profile else self.class_vectors
                relative = clip_relative_scores(features, vectors, self.clip.logit_scale)
                if use_camera_profile:
                    self._check_camera_views(image, coords[start:start + 16], relative, start, features)
                values, ranks = relative.topk(2, dim=1)
                for offset, (pair, indices) in enumerate(zip(values.tolist(), ranks.tolist())):
                    idx = start + offset
                    detections.append((coords[idx], float(scores[idx]),
                                       (self.classes[indices[0]], pair[0]), (self.classes[indices[1]], pair[1])))
            if camera:
                self.camera_suggestions = self._camera_predictions(batches)
            return detections
