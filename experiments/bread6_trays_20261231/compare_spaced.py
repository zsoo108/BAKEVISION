"""Offline comparison of default CLIP crops and crops that retain the whole box."""
import argparse
import hashlib
import json
import os
import sys
from itertools import combinations
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def separated(boxes):
    # Only used for reporting. Axis-aligned annotation boxes can overlap on separate breads.
    return len(boxes) >= 2 and all(
        a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
        for a, b in combinations(boxes, 2)
    )


def square_crop(image, box, color):
    x, y, right, bottom = box
    crop = image.crop((floor(x), floor(y), ceil(right), ceil(bottom)))
    side = max(crop.size)
    return ImageOps.pad(crop, (side, side), color=color)


def cases():
    manifest = read(HERE / 'dataset/manifest.json')
    for row in manifest['records']:
        if row['split'] in ('test', 'challenge') or row['id'] == '164104926':
            path = ROOT / row['source']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f"Image changed: {row['id']}")
            yield row, path


def infer():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    from backend.catalog import ACTIVE_CLASSES
    from backend.services.dino_clip import (
        CONFIG, LocalRunner, clip_relative_scores, photo_clip_configuration,
    )

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    prompts, class_ids = photo_clip_configuration()
    folder = ROOT / 'models/dino-clip'
    model = LocalRunner(folder / 'dino', folder / 'clip', clip_prompt_sets=prompts)
    mean = tuple(round(channel * 255) for channel in model.clip_processor.image_processor.image_mean)

    def item(box, label, margin):
        code = class_ids[label]
        active = code in ACTIVE_CLASSES
        return dict(box=box, class_id=code if active else None, gap=margin,
                    review=not active or margin < CONFIG['score_gap_review_threshold'])

    results = {}
    for row, path in cases():
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
        if image.size != (row['width'], row['height']):
            raise ValueError('Annotation dimensions changed')
        # Detect exactly once. Both classifiers receive the same boxes, never the labels.
        found = model(image)
        baseline = [item(box, top[0], top[1] - second[1]) for box, _, top, second in found]
        padded = []
        with torch.inference_mode():
            for start in range(0, len(found), 16):
                batch = found[start:start+16]
                crops = [square_crop(image, d[0], mean) for d in batch]
                pixels = model.clip_processor(images=crops, return_tensors='pt')
                features = model.clip.get_image_features(**pixels)
                scores = clip_relative_scores(features, model.class_vectors, model.clip.logit_scale)
                values, indices = scores.topk(2, dim=1)
                for d, pair, ranks in zip(batch, values.tolist(), indices.tolist(), strict=True):
                    padded.append(item(d[0], model.classes[ranks[0]], pair[0] - pair[1]))
        results[row['id']] = dict(sha256=row['sha256'], baseline=baseline, padded=padded)
        print(row['id'], len(found), flush=True)
    return results


def score(results):
    from evaluate import measure, summarize

    groups = {}
    for row, _ in cases():
        sample = results[row['id']]
        if sample['sha256'] != row['sha256']:
            raise ValueError('Image does not match prediction')
        if [d['box'] for d in sample['baseline']] != [d['box'] for d in sample['padded']]:
            raise ValueError('A crop comparison requires the same detection boxes')
        metrics = {key: measure(row, sample[key]) for key in ('baseline', 'padded')}
        if separated(row['boxes']):
            print('spaced', row['id'], row['split'], 'targets', len(row['boxes']))
            for method, data in metrics.items():
                print(method, {k: data[k] for k in ('located', 'correct', 'first_choice', 'unmatched', 'review')})
        groups.setdefault(row['split'], []).append(metrics)
    for split, rows in groups.items():
        for method in ('baseline', 'padded'):
            print(split, method, summarize([r[method] for r in rows]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['infer', 'score'])
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    if args.step == 'score':
        score(read(args.result))
    else:
        if args.result.exists():
            parser.error('Use a new result file to preserve the previous run.')
        data = infer()
        args.result.parent.mkdir(parents=True, exist_ok=True)
        with args.result.open('x', encoding='utf8') as output:
            json.dump(data, output, ensure_ascii=False)
