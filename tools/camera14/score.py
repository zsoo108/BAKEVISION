"""Score the virtual camera on labeled trays, and check class coverage on tiled images."""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/clip_cpu_bread20_20261130'))
from tray_compare import localization


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def score(inputs, output):
    groups = dict(panel=Counter(), tray=Counter())
    times = []
    for sample in read(inputs / 'cases.json'):
        name = sample['name']
        group = name.split('-')[0]
        result = read(output / (name + '.json'))
        if (result['width'], result['height']) != (960, 720):
            raise ValueError('Wrong frame dimensions')
        if result.get('warnings'):
            print(name, 'warnings', result['warnings'])
        times.append(result['metrics']['inference_ms'] / 1000)
        rows = result['detections']
        if group == 'motion':
            expected = sample['expected_count']
            print(name, dict(expected_count=expected, detections=len(rows),
                             matched_count=(len(rows) == expected if expected is not None else None),
                             expected_class=sample['class_id'],
                             primary_classes=[r['class_id'] for r in rows if not r['needs_review']],
                             class_selection=sum(r['needs_review'] for r in rows),
                             count_reviews=sum(r.get('camera_count_review', False) for r in rows)))
            continue
        boxes = [r['box'] for r in rows]
        truth = sample['truth']
        counts = Counter(targets=len(truth), detections=len(boxes))
        if group == 'panel':
            # Some tiles contain multiple or partial pastries. This is a class
            # presence check within a tile, not per-object localization accuracy.
            for index, target in enumerate(truth):
                tile = [r for r, (a,b,c,d) in zip(rows,boxes,strict=True)
                        if int((a+c)/960) + 2*int((b+d)/720) == index]
                primary = any(r['class_id'] == target['class_id'] and not r['needs_review'] for r in tile)
                alternative = any(r.get('camera_alternative', {}).get('class_id') == target['class_id'] for r in tile)
                counts['primary'] += primary
                counts['additional'] += alternative and not primary
                print('class', target['class_id'], 'primary' if primary else 'alternative' if alternative else 'missing')
        else:
            # These are the same two unlabeled peripheral regions as in bread6_trays/evaluate.py,
            # projected from 500x440 into a centered 818x720 video frame.
            ignored = []
            if name == 'tray-177796583':
                ignored = [[71+x*818/500, y*720/440, 71+r*818/500, b*720/440]
                           for x,y,r,b in ((0,72,125,195),(400,110,500,248))]
            geo = localization(dict(truth=truth, boxes=boxes, ignore=ignored))
            counts.update(located=len(geo['matches']), unmatched=len(geo['false_positive']),
                          ignored=len(geo['ignored']))
            for i,j in geo['matches'].items():
                target = truth[j]['class_id']
                counts['primary'] += rows[i]['class_id'] == target and not rows[i]['needs_review']
                counts['additional'] += rows[i].get('camera_alternative', {}).get('class_id') == target
        counts['suggestions'] = sum('camera_alternative' in r for r in rows)
        counts['view_changes'] = sum(r.get('camera_view_changed', False) for r in rows)
        counts['count_reviews'] = sum(r.get('camera_count_review', False) for r in rows)
        groups[group].update(counts)
        print(name, dict(counts))
    for group, totals in groups.items():
        if totals:
            print(group, dict(totals))
    print('inference seconds (minimum / median / maximum)',
          *(round(n, 1) for n in (min(times), statistics.median(times), max(times))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    score(args.inputs, args.results)
