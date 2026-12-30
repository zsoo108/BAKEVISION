import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from shutil import copy2

from PIL import Image, ImageDraw, ImageOps

project = Path.cwd()
out = Path(__file__).resolve().parent
source = project / 'experiments/bplusplus_real_training_20261123'
target = out / 'reviewed_dataset'
base = json.loads((source / 'bplusplus_train_candidates.coco.json').read_text(encoding='utf-8'))
review = json.loads((source / 'review_manifest.json').read_text(encoding='utf-8'))
names = ['bagel', 'croissant', 'custardcreambread', 'pizzabread', 'redbeanbread', 'saltbread', 'soboro', 'whitebread']
assert {c['id']: c['name'] for c in base['categories']} == dict(enumerate(names))
assert not target.exists(), f'Existing output preserved: {target}'
records = {r['image_id']: r for r in review['records']}
ids = {Path(i['file_name']).stem for i in base['images']}
assert ids == {k for k, r in records.items() if r['status'] == 'train_candidate'}

def fingerprints(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        raster = ImageOps.exif_transpose(image).convert('L')
        hashes = []
        for variant in [raster, ImageOps.mirror(raster)]:
            pixels = list(variant.resize((9, 8), Image.Resampling.LANCZOS).getdata())
            bits = (pixels[y * 9 + x] > pixels[y * 9 + x + 1] for y in range(8) for x in range(8))
            hashes.append(sum(bit << n for n, bit in enumerate(bits)))
        return sha, hashes, raster.size

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

source_fp = {k: fingerprints(source / records[k]['file']) for k in sorted(ids)}
assert len({v[0] for v in source_fp.values()}) == len(source_fp)
roots = [project / p for p in ['data', 'artifacts', 'test_images', 'experiments']] + [project.parent / 'BAKEVISION_synthetic_trays_200/images']
known_sources = {(source / records[k]['file']).resolve() for k in ids}
matches = {k: [] for k in ids}
nearest = {k: 64 for k in ids}
checked = 0
unreadable = []
heldout_found = False
for root in roots:
    assert root.is_dir(), root
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if (Path(folder) / d).resolve() != out]
        for name in files:
            path = Path(folder) / name
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'} or path.resolve() in known_sources:
                continue
            try:
                sha, hashes, _ = fingerprints(path)
            except (OSError, ValueError) as exc:
                unreadable.append({'path': str(path.relative_to(project.parent)), 'error': str(exc)})
                continue
            checked += 1
            heldout_found |= path.stem == '27111a7799d70394'
            for k, (ref_sha, ref_hashes, _) in source_fp.items():
                distance = min((a ^ b).bit_count() for a in hashes for b in ref_hashes)
                nearest[k] = min(nearest[k], distance)
                if sha == ref_sha or distance <= 6:
                    matches[k].append({'path': str(path.relative_to(project.parent)), 'sha256_equal': sha == ref_sha, 'dhash_distance': distance})
assert heldout_found
print('compared', checked, 'matches', matches, 'nearest', nearest, 'unreadable', len(unreadable), flush=True)

for folder in ('images/train', 'labels/train', 'overlays'):
    (target / folder).mkdir(parents=True)
base['licenses'] = [{'id': 1, 'name': 'CC BY 2.0 (photos)', 'url': 'https://creativecommons.org/licenses/by/2.0/'}]
base['info'] = {'description': 'Real multi-croissant photos for train only. Source box attribution: Google Open Images, CC BY 4.0. Decisions and photo attributions in review.csv.'}
ObjectCount = Counter()
accepted = []
saved_annotations = []
saved_images = []
for row in base['images']:
    file = Path(row['file_name'])
    key = file.stem
    w, h = row['width'], row['height']
    sha, _, actual_size = source_fp[key]
    assert actual_size == (w, h)
    record = records[key]
    if matches[key]:
        record.update(status='hold', reason='Potential duplicate flagged. See duplicate_check.json.')
        continue
    anns = [a for a in base['annotations'] if a['image_id'] == row['id']]
    assert len(anns) == record['confirmed_target_count'] and len({tuple(a['bbox']) for a in anns}) == len(anns)
    lines = []
    with Image.open(source / file) as im:
        overlay = ImageOps.exif_transpose(im).convert('RGB')
    draw = ImageDraw.Draw(overlay)
    for n, ann in enumerate(anns, start=1):
        x, y, bw, bh = ann['bbox']
        cls = ann['category_id']
        assert 0 <= x < w and 0 <= y < h and 0 < bw <= w - x + 1e-9 and 0 < bh <= h - y + 1e-9
        assert cls == 1
        vals = [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
        lines.append(f'{cls} ' + ' '.join(f'{f:.9f}' for f in vals))
        _, cx, cy, dw, dh = map(float, lines[-1].split())
        recon = [(cx - dw / 2) * w, (cy - dh / 2) * h, dw * w, dh * h]
        assert max(abs(p - q) for p, q in zip(recon, ann['bbox'])) < 0.001
        draw.rectangle((x, y, min(w - 1, x + bw), min(h - 1, y + bh)), outline=['#42c6fb','#fdfa76','#7efc97'][n-1], width=4)
        draw.text((x+5, y+4), f'{n} croissant', fill='white', stroke_fill='black', stroke_width=2)
        ObjectCount[cls] += 1
    overlay.thumbnail((570, 430))
    overlay.save(target / 'overlays' / file.name, quality=91)
    copy2(source / file, target / 'images/train' / file.name)
    (target / 'labels/train' / f'{key}.txt').write_text('\n'.join(lines) + '\n', encoding='ascii')
    saved_images.append({**row, 'file_name': f'images/train/{file.name}', 'sha256': sha})
    saved_annotations.extend(anns)
    record.update(artifact_file=f'images/train/{file.name}', session_group=row['session_group'], sha256=sha, occluded_count=sum(a['occluded'] for a in anns))
    accepted.append(key)

assert len(list((target / 'images/train').iterdir())) == len(list((target / 'labels/train').iterdir())) == len(saved_images)
assert len(saved_annotations) == sum(ObjectCount.values())
dump(target / 'annotations.coco.json', {**base, 'images': saved_images, 'annotations': saved_annotations})
dump(target / 'duplicate_check.json', {'readable_images': checked, 'unreadable': unreadable, 'roots': [str(r.relative_to(project.parent)) for r in roots], 'exact_and_dhash_le_6': matches, 'nearest_distance_including_mirror': nearest, 'independent_eval_id_observed': heldout_found})
statuses = {k: [r['image_id'] for r in records.values() if r['status'] == k] for k in ('train_candidate','hold','exclude')}
dump(target / 'selection.json', {'split': 'train_only', 'counts': {key: len(value) for key, value in statuses.items()}, 'object_counts_by_id': dict(ObjectCount), 'ids': statuses, 'status_scope': 'previously downloaded and reviewed source pool'})
fields = ['image_id','status','confirmed_target_count','reason','size','author','original_url','license','session_group','source_boxes','source_group_boxes','artifact_file','sha256','occluded_count']
with (target / 'review.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(records.values())
dump(target / 'class_map.json', dict(enumerate(names)))
print('accepted', accepted, 'status counts', {key: len(value) for key, value in statuses.items()}, 'class counts', dict(ObjectCount))

