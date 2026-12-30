"""Build an isolated, source-grouped bread dataset. Does not train a model."""
import hashlib
import itertools
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

from scripts.audit_rtdetr_dataset import NAMES

OUT = Path('artifacts/rtdetr_bread_dataset_v1')
SPLITS = ('train', 'valid', 'test')
EXTENSIONS = {'.png', '.jpg', '.jpeg'}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_keys(path):
    stem = re.sub(r'^(train|valid|test)_', '', path.stem.split('.rf.')[0], flags=re.I).lower()
    clip = re.match(r'(win_\d{8}_\d{2}_\d{2}_\d{2}_pro)_mp4-\d+', stem)
    return stem, clip[1] if clip else None


def split_sources():
    root = Path('data/bread')
    rows = []
    for split in SPLITS:
        folder = root/split
        for path in sorted((folder/'images').iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            label = folder/'labels'/f'{path.stem}.txt'
            lines = label.read_text(encoding='utf-8-sig').split()
            cls, *box = map(float, lines)
            assert len(box)==4 and cls == int(cls) and 0 <= cls < 8
            with Image.open(path) as image:
                assert image.size==(640,640)
                hash_bits = int(str(imagehash.phash(image.convert('RGB'))),16)
            stem, video = source_keys(path)
            rows.append(dict(source=str(path), label=str(label), cls=int(cls), box=box,
                             sha256=fingerprint(path), phash=hash_bits, stem=stem, video=video))
    clean_hashes = Counter(fingerprint(path) for path in Path('data/bread_clean').glob('*/images/*')
                           if path.suffix.lower() in EXTENSIONS)
    assert Counter(x['sha256'] for x in rows)==clean_hashes
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    first = {}
    for i,row in enumerate(rows):
        for field in ('sha256','stem','video'):
            if row[field] is not None:
                key = field,row[field]
                union(i,first.setdefault(key,i))
    similar=[]
    for i,j in itertools.combinations(range(len(rows)),2):
        if (rows[i]['phash']^rows[j]['phash']).bit_count()<=5:
            similar.append((i,j))
            union(i,j)
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[find(i)].append(i)
    groups=list(groups.values())
    vectors=np.array([np.bincount([rows[i]['cls'] for i in group],minlength=8) for group in groups])
    target=np.array([.70,.15,.15])[:,None]*vectors.sum(axis=0)
    rng=random.Random(42)
    best=None
    for trial in range(28):
        counts=np.zeros((3,8),dtype=int)
        assignment=[0]*len(groups)
        order=sorted(range(len(groups)),key=lambda i:(-len(groups[i])*rng.uniform(.8,1.2),rng.random()))
        for i in order:
            vector=vectors[i]
            # Choose the smallest increase in squared proportional deviation from class targets.
            cost=((2*(counts-target)*vector+vector**2)/target).sum(axis=1)
            selected=int(np.argmin(cost))
            assignment[i]=selected
            counts[selected]+=vector
        score=int((counts==0).sum())*10000+float(((counts-target)**2/target).sum())
        if best is None or score<best[0]:
            best=(score,assignment,counts.copy())
    _,assignment,counts=best
    for g,indices in enumerate(groups):
        destination=SPLITS[assignment[g]]
        for i in indices:
            rows[i].update(split=destination,group=f'g{g:04d}',id=f'real_{i:04d}')
    assert all(rows[i]['split']==rows[j]['split'] for i,j in similar)
    for field in ('sha256','stem','video','group'):
        memberships=defaultdict(set)
        for row in rows:
            if row[field] is not None:
                memberships[row[field]].add(row['split'])
        assert all(len(v)==1 for v in memberships.values())
    assert (counts>0).all(), counts
    for row in rows:
        img=OUT/row['split']/'images'/f"{row['id']}{Path(row['source']).suffix.lower()}"
        label=OUT/row['split']/'labels'/f"{row['id']}.txt"
        img.parent.mkdir(parents=True,exist_ok=True)
        label.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(row['source'],img)
        shutil.copyfile(row['label'],label)
        row.update(kind='real_single',image=img.relative_to(OUT).as_posix(),yolo=label.relative_to(OUT).as_posix(),
                   license='MIT as published by Roboflow bread v4',
                   source_url='https://universe.roboflow.com/breads-rlrso/bread-1azfu/dataset/4')
    write_json(OUT/'real_manifest.json', rows)
    stats=dict(groups=len(groups), largest_groups=sorted(map(len,groups),reverse=True)[:10],
               similar_pairs=len(similar),cross_split_similar=0,cross_split_video=0,
               cross_split_sha256=0,cross_split_source_stem=0, raw_mirror_identical=True,
               class_names=NAMES,real_by_split=dict(zip(SPLITS,counts.tolist())))
    write_json(OUT/'split_audit.json', stats)
    print(stats,flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    split_sources()
