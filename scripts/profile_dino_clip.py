"""Offline stage profiling with the same weights, thresholds and crops as the POS."""
import argparse
import hashlib
import io
import json
import statistics
from math import ceil, floor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import psutil
from PIL import Image, ImageOps

from backend.services import dino_clip as service
from scripts.benchmark_pos_vision import evaluate
from scripts.experiment_dino_clip_20 import EXTRA


class ProfiledRunner(service.LocalRunner):
    def __call__(self, image):
        self.stages = {}
        self.input_shape = None
        config = service.CONFIG
        with self.torch.inference_mode():
            start = perf_counter()
            inputs = self.dino_processor(images=image, text=config['dino_prompt'], return_tensors='pt')
            self.input_shape = list(inputs.pixel_values.shape)
            self.stages['preprocess'] = perf_counter() - start
            start = perf_counter()
            raw = self.dino(**inputs)
            self.stages['dino_forward'] = perf_counter() - start
            start = perf_counter()
            found = self.dino_processor.post_process_grounded_object_detection(
                raw, inputs.input_ids, box_threshold=config['box_threshold'],
                text_threshold=config['text_threshold'], target_sizes=[(image.height, image.width)])[0]
            self.stage_counts = {'dino_after_thresholds': len(found['boxes'])}
            boxes, scores = service.filter_detection_boxes(
                found['boxes'], found['scores'], image.width, image.height, self.nms,
                counts=self.stage_counts)
            coords, scores = boxes.tolist(), scores.tolist()
            self.stages['filter_nms'] = perf_counter() - start
            self.stages.update(crop=0., clip=0.)
            detections = []
            for offset in range(0, len(coords), 16):
                start = perf_counter()
                crops = [image.crop((floor(x1), floor(y1), ceil(x2), ceil(y2)))
                         for x1, y1, x2, y2 in coords[offset:offset + 16]]
                self.stages['crop'] += perf_counter() - start
                start = perf_counter()
                pixels = self.clip_processor(images=crops, return_tensors='pt')
                features = self.clip.get_image_features(**pixels)
                relative = service.clip_relative_scores(features, self.class_vectors, self.clip.logit_scale)
                values, ranks = relative.topk(2, dim=1)
                for i, (pair, indices) in enumerate(zip(values.tolist(), ranks.tolist()), offset):
                    detections.append((coords[i], scores[i], (self.classes[indices[0]], pair[0]),
                                       (self.classes[indices[1]], pair[1])))
                self.stages['clip'] += perf_counter() - start
            return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import sqlite3
    import torch
    from transformers import AutoProcessor, CLIPModel
    from torchvision.ops import nms

    root = Path('data/real_tray_workspace_v1')
    reviews = json.loads((root/'reviews.json').read_text(encoding='utf-8-sig'))['reviews']
    samples = json.loads((root/'catalog_snapshot.json').read_text(encoding='utf-8-sig'))['samples']
    with sqlite3.connect(Path('backend/storage/bakery.sqlite3').resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        products = [dict(row) for row in db.execute('SELECT * FROM products ORDER BY class_id')]
    service.CONFIG = {**service.CONFIG, 'clip_prompt_sets': {**service.CONFIG['clip_prompt_sets'], **EXTRA}}
    classes = json.loads(Path('data/bread20_preparation/classes.json').read_text(encoding='utf-8-sig'))['classes']
    service.CLASS_IDS = {row['name'].replace('_', ''): row['class_id'] for row in classes}
    assert set(service.CLASS_IDS) == set(service.CONFIG['clip_prompt_sets'])
    reference = json.loads(Path('artifacts/dino_clip_cpu_20261119/vision_benchmark_dino20.json').read_text(encoding='utf-8'))
    measure = psutil.Process()
    rows, initializations = [], []
    for threads in (4, 2):
        torch.set_num_threads(threads)
        start = perf_counter()
        runner = ProfiledRunner('models/dino-clip/dino', 'models/dino-clip/clip')
        initializations.append(dict(threads=threads, seconds=perf_counter()-start))
        analyzer = service.DinoClip()
        analyzer.runner = runner
        for repeat in range(3):
            for sample in samples:
                key = sample['id']
                if key not in reference['samples']:
                    continue
                content = Path(sample['image_path']).read_bytes()
                assert hashlib.sha256(content).hexdigest() == reference['samples'][key]['sha256']
                # Instrument the same Pillow calls as the analyzer without changing its input.
                decode_time = []
                transpose = ImageOps.exif_transpose

                def timed_transpose(image, *args, **kwargs):
                    start = perf_counter()
                    result = transpose(image, *args, **kwargs)
                    decode_time.append(perf_counter()-start)
                    return result

                with patch.object(ImageOps, 'exif_transpose', timed_transpose):
                    start = perf_counter()
                    result = analyzer.analyze(content, products)
                    total = perf_counter()-start
                stages = dict(runner.stages)
                stages['preprocess'] += sum(decode_time)
                stages['response_and_unattributed'] = total-sum(stages.values())
                w, h = result['width'], result['height']
                truth = [([(b['x']-b['w']/2)*w, (b['y']-b['h']/2)*h,
                           (b['x']+b['w']/2)*w, (b['y']+b['h']/2)*h], b['class_id'])
                         for b in reviews[key]['boxes']]
                predictions = result['detections']
                ref = reference['samples'][key]['detections']
                same = len(ref)==len(predictions) and all(
                    (a['class_id'], a['second_class'], a['needs_review']) ==
                    (b['class_id'], b['second_class'], b['needs_review'])
                    and max(abs(x-y) for x,y in zip(a['box'], b['box'])) < .02
                    for a,b in zip(predictions,ref))
                rows.append(dict(threads=threads, repeat=repeat, id=key, input_shape=runner.input_shape,
                                 total=total, stages=stages, rss_mib=measure.memory_info().rss/1024**2,
                                 same_as_previous=same, detections=predictions, scores=evaluate(predictions, truth)))
                print(threads, repeat, key, round(total, 3), same, flush=True)
        del analyzer, runner
    summary = {}
    for threads in (4, 2):
        warm = [r for r in rows if r['threads']==threads and r['repeat']>0]
        summary[threads] = dict(mean=statistics.mean(r['total'] for r in warm),
                                median=statistics.median(r['total'] for r in warm),
                                maximum=max(r['total'] for r in warm),
                                max_observed_rss_mib=max(r['rss_mib'] for r in warm),
                                mean_stages={k:statistics.mean(r['stages'][k] for r in warm)
                                             for k in warm[0]['stages']})
    args.output.write_text(json.dumps(dict(initializations=initializations, summary=summary, runs=rows),
                                      indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
