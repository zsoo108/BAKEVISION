"""Compare the POS vision engines offline. Run each engine in a fresh process."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

import psutil

from scripts.experiment_dino_clip_20 import EXTRA, overlap


def evaluate(detections, truth, eligible=None):
    scoped_truth = [i for i, (_, cls) in enumerate(truth) if eligible is None or cls in eligible]
    pairs = sorted(((overlap(d['box'], box), i, j)
                    for i, d in enumerate(detections) for j, (box, _) in enumerate(truth)), reverse=True)
    matched, used = {}, set()
    for iou, i, j in pairs:
        if iou < .5:
            break
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    scope = set(scoped_truth)
    # Boxes matched to known, unsupported objects are excluded only from the scoped score.
    considered = [i for i in range(len(detections)) if i not in matched or matched[i] in scope]
    paired = {i: j for i, j in matched.items() if j in scope}
    wrong = {i for i, j in paired.items() if detections[i]['class_id'] != truth[j][1]}
    flagged = {i for i in considered if detections[i].get('needs_review')}
    unmatched = [i for i in considered if i not in paired]
    actual = Counter(truth[j][1] for j in scoped_truth)
    predicted = Counter(detections[i]['class_id'] for i in considered)
    missed = len(scoped_truth) - len(paired)
    return dict(actual=sum(actual.values()), detected=len(considered), matched=len(paired),
                correct=len(paired)-len(wrong), wrong_class=len(wrong),
                missed=missed, false_boxes=len(unmatched), flagged=len(flagged),
                manual_actions=len(wrong | flagged | set(unmatched)) + missed,
                correct_quantity_classes=[cls for cls in sorted(actual) if actual[cls] == predicted[cls]],
                actual_counts=actual, predicted_counts=predicted, exact=actual == predicted,
                matches=[dict(prediction=i, truth=j, iou=overlap(detections[i]['box'], truth[j][0]))
                         for i, j in paired.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=['yolo', 'dino9', 'dino20'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch

    workspace = Path('data/real_tray_workspace_v1')
    reviews = json.loads((workspace/'reviews.json').read_text(encoding='utf-8-sig'))['reviews']
    catalog = json.loads((workspace/'catalog_snapshot.json').read_text(encoding='utf-8-sig'))['samples']
    samples = []
    for sample in catalog:
        review = reviews.get(sample['id'], {})
        checks = review.get('checks', {})
        if review.get('status') != 'fit' or not all(checks.get(k) for k in ('recheck_done','class_correct','objects_complete')):
            continue
        w, h = sample['width'], sample['height']
        truth = [([(b['x']-b['w']/2)*w, (b['y']-b['h']/2)*h,
                   (b['x']+b['w']/2)*w, (b['y']+b['h']/2)*h], b['class_id']) for b in review['boxes']]
        content = Path(sample['image_path']).read_bytes()
        if hashlib.sha256(content).hexdigest() != sample['sha256']:
            raise ValueError(f"Image hash mismatch for {sample['id']}")
        samples.append((sample, content, truth))
    if len(samples) != 2:
        raise ValueError('Benchmark expects two reviewed trays')
    database = Path('backend/storage/bakery.sqlite3').resolve().as_uri()
    with sqlite3.connect(database+'?mode=ro', uri=True) as connection:
        connection.row_factory = sqlite3.Row
        products = [dict(row) for row in connection.execute('SELECT * FROM products ORDER BY class_id')]
    process = psutil.Process()
    rss = lambda: round(process.memory_info().rss / (1024**2), 1)
    if args.engine == 'yolo':
        os.environ['YOLO_OFFLINE'] = 'true'
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        from backend.services import detector
        from ultralytics import YOLO, settings

        if settings['sync']:
            raise RuntimeError('Disable Ultralytics analytics in the isolated benchmark environment before running')
        service = detector.Detector()
        started = perf_counter()
        before = rss()
        service.model = YOLO('models/best.pt')

        def infer(content):
            return service.detect(content, .25, products)
    else:
        from backend.services import dino_clip
        from transformers import CLIPModel
        from torchvision.ops import nms

        started = perf_counter()
        before = rss()
        if args.engine == 'dino20':
            groups = {**dino_clip.CONFIG['clip_prompt_sets'], **EXTRA}
            classes = json.loads(Path('data/bread20_preparation/classes.json').read_text(encoding='utf-8-sig'))['classes']
            class_ids = {row['name'].replace('_', ''): row['class_id'] for row in classes}
            if set(groups) != set(class_ids) or set(class_ids.values()) != {p['class_id'] for p in products}:
                raise ValueError('The prompts and SQLite catalog must cover the same classes')
            # This configuration exists only inside the isolated benchmark process.
            dino_clip.CONFIG = {**dino_clip.CONFIG, 'clip_prompt_sets': groups}
            dino_clip.CLASS_IDS = class_ids
        runner = dino_clip.LocalRunner('models/dino-clip/dino', 'models/dino-clip/clip')
        service = dino_clip.DinoClip()
        service.runner = runner

        def infer(content):
            return service.analyze(content, products)
    load = perf_counter() - started
    after_load = rss()
    runs = []
    rows = {}
    for step in range(7):
        sample, content, truth = samples[step % len(samples)]
        tick = perf_counter()
        result = infer(content)
        elapsed = perf_counter() - tick
        if (result['width'], result['height']) != (sample['width'], sample['height']):
            raise ValueError('Label and inference dimensions differ')
        runs.append(dict(id=sample['id'], seconds=elapsed, rss_mib=rss()))
        if sample['id'] not in rows:
            detections = result['detections']
            rows[sample['id']] = dict(split=sample['split'], sha256=sample['sha256'],
                                      size=[result['width'],result['height']], detections=detections,
                                      scores=evaluate(detections, truth), supported8=evaluate(detections, truth, set(range(8))),
                                      stage_counts=result.get('stage_counts'))
        print(args.engine, step+1, sample['id'], round(elapsed, 3), flush=True)
    warm = sorted(row['seconds'] for row in runs[1:])
    record = dict(engine=args.engine, environment=dict(os=platform.platform(),
                  cpu=os.getenv('PROCESSOR_IDENTIFIER'), logical_cpus=os.cpu_count(),
                  device='CPU', torch=torch.__version__, torch_threads=torch.get_num_threads(),
                  engine_version=importlib.metadata.version('ultralytics' if args.engine=='yolo' else 'transformers')),
                  load_seconds=load, first_seconds=runs[0]['seconds'], warm_mean=statistics.mean(warm),
                  warm_median=statistics.median(warm), warm_p95=warm[math.ceil(.95*len(warm))-1],
                  rss_before_load_mib=before, rss_loaded_mib=after_load,
                  rss_max_sample_mib=max(row['rss_mib'] for row in runs), runs=runs, samples=rows)
    args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
