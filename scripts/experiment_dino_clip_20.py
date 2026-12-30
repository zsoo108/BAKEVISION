"""Offline, paired CLIP experiment using the production DINO boxes."""
import argparse
import json
from collections import Counter
from math import ceil, floor
from pathlib import Path

from PIL import Image

from backend.services.dino_clip import CONFIG, LocalRunner, clip_class_vectors, clip_relative_scores


# Keys are normalized class names from data/bread20_preparation/classes.json.
EXTRA = CONFIG['clip_extra_prompt_sets']


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def compare(boxes, truth, predicted):
    ranked = sorted(
        ((overlap(box, actual), i, j) for i, box in enumerate(boxes)
         for j, (actual, _) in enumerate(truth)), reverse=True)
    used_boxes, used_truth = set(), set()
    correct = 0
    for iou, i, j in ranked:
        if iou < .5:
            break
        if i not in used_boxes and j not in used_truth:
            used_boxes.add(i)
            used_truth.add(j)
            correct += predicted[i] == truth[j][1]
    return dict(actual=len(truth), detected=len(boxes), matched=len(used_boxes), correct=correct,
                wrong_class=len(used_boxes)-correct, missed=len(truth)-len(used_truth),
                unmatched_boxes=len(boxes)-len(used_boxes),
                count_exact=Counter(predicted)==Counter(label for _, label in truth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workspace = Path('data/real_tray_workspace_v1')
    reviews = json.loads((workspace/'reviews.json').read_text(encoding='utf-8-sig'))['reviews']
    samples = json.loads((workspace/'catalog_snapshot.json').read_text(encoding='utf-8-sig'))['samples']
    baseline = CONFIG['clip_prompt_sets']
    extended = {**baseline, **EXTRA}
    classes = json.loads(Path('data/bread20_preparation/classes.json').read_text(encoding='utf-8-sig'))['classes']
    class_ids = {row['name'].replace('_', ''): row['class_id'] for row in classes}
    if set(extended) != set(class_ids) or sorted(class_ids.values()) != list(range(20)):
        raise ValueError('Prompt classes do not match the 20-class catalog')
    variants = {
        'baseline_9_multi': baseline,
        'expanded_20_single': {name: [prompts[0]] for name, prompts in extended.items()},
        'expanded_20_multi': extended,
    }
    runner = LocalRunner('models/dino-clip/dino', 'models/dino-clip/clip')
    rows = []
    with runner.torch.inference_mode():
        embeddings = {}
        for name, groups in variants.items():
            inputs = runner.clip_processor(text=[p for group in groups.values() for p in group],
                                           padding=True, return_tensors='pt')
            embeddings[name] = clip_class_vectors(runner.clip.get_text_features(**inputs),
                                                  [len(group) for group in groups.values()])
        for sample in samples:
            review = reviews.get(sample['id'], {})
            checks = review.get('checks', {})
            if review.get('status') != 'fit' or not all(checks.get(k) for k in ('recheck_done', 'class_correct', 'objects_complete')):
                continue
            with Image.open(sample['image_path']) as source:
                image = source.convert('RGB')
            detections = runner(image)
            boxes = [d[0] for d in detections]
            w, h = image.size
            truth = [([(b['x']-b['w']/2)*w, (b['y']-b['h']/2)*h,
                       (b['x']+b['w']/2)*w, (b['y']+b['h']/2)*h], b['class_id']) for b in review['boxes']]
            runs = {}
            if boxes:
                crops = [image.crop((floor(x1), floor(y1), ceil(x2), ceil(y2))) for x1, y1, x2, y2 in boxes]
                pixels = runner.clip_processor(images=crops, return_tensors='pt')
                features = runner.clip.get_image_features(**pixels)
            for name, groups in variants.items():
                predictions = []
                if boxes:
                    class_names = list(groups)
                    scores = clip_relative_scores(features, embeddings[name], runner.clip.logit_scale)
                    values, indices = scores.topk(2, dim=1)
                    for pair, ranks in zip(values.tolist(), indices.tolist()):
                        predictions.append(dict(class_id=class_ids[class_names[ranks[0]]], top=class_names[ranks[0]],
                                                second=class_names[ranks[1]], scores=pair,
                                                needs_review=pair[0]-pair[1] < CONFIG['score_gap_review_threshold']))
                runs[name] = dict(**compare(boxes, truth, [p['class_id'] for p in predictions]),
                                  review_count=sum(p['needs_review'] for p in predictions),
                                  predictions=predictions)
            print(sample['id'], {k: v['correct'] for k, v in runs.items()}, flush=True)
            rows.append(dict(id=sample['id'], split=sample['split'], truth=truth, boxes=boxes,
                             dino_scores=[d[1] for d in detections], stages=runner.stage_counts, runs=runs))
    args.output.write_text(json.dumps(dict(variants=variants, samples=rows), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
