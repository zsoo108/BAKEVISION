"""Merge round-one vectors with manually reviewed new photos, preserving the old split."""
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import psutil
from PIL import Image

OUT = Path(__file__).resolve().parent
BASE = OUT.with_name('clip_cpu_bread20_20261130')
sys.path.insert(0, str(BASE))
from features import Encoder, ROOT, crop, digest, read, save

DCT = np.cos((np.pi/32)*np.arange(8)[:,None]*(np.arange(32)+.5))
DCT[0] /= np.sqrt(2)


def fingerprint(image):
    pixels = np.asarray(image.convert('L').resize((32,32), Image.Resampling.LANCZOS), dtype=np.float32)
    coefficients = (DCT @ pixels @ DCT.T).ravel()[1:]
    return np.packbits(coefficients > np.median(coefficients)).tobytes()


def author_group(author):
    return 'external:' + ' '.join(author.casefold().split())


def commons_key(url):
    return unquote(url.split('File:')[-1]).replace(' ', '_').casefold()


def load_reviews():
    # The CSV is an explicit allowlist from visual review, with optional normalized xyxy crops.
    with (OUT/'reviewed.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            yield int(row['class_id']), row['id'], row['xyxy'], row['review']


def main():
    from tray_features import records
    os.environ['HF_HUB_OFFLINE']='1'
    previous = np.load(BASE/'embeddings.npz',allow_pickle=False)
    base = read(BASE/'dataset.json')
    assert np.array_equal(previous['id'], [r['id'] for r in base])
    assert np.array_equal(previous['y'], [r['class_id'] for r in base])
    assert np.array_equal(previous['split'], [r['split'] for r in base])
    assert previous['X'].shape == (1720,512)

    originals = {r['sha256']:{**r,'source':r['path']} for r in base + records()}
    hashes = set(originals)
    authors = {author_group(r['author']):r['split'] for r in base if r.get('author')}
    previous_titles = {commons_key(r['source_url']) for r in originals.values() if r.get('source_url')}
    previous_titles |= {commons_key(r['source_url']) for r in base if r.get('source_url')}
    # Compute original-image pHashes once. Tray images and the original single-bread corpus
    # are included so newly acquired copies cannot cross the existing split boundary.
    known = [(int.from_bytes(fingerprint(crop({'path':r['source']})), 'big'),r['source'])
             for r in originals.values()]
    candidate_rows = [row for name in ('candidates.json','targeted.json','category_candidates.json','local_candidates.json')
                      if (OUT/name).is_file() for row in read(OUT/name)]
    candidates = {(r['class_id'],r['id']):r for r in candidate_rows if 'path' in r}

    reviewed, rejected = [], []
    for class_id, cid, xyxy, note in load_reviews():
        item = candidates[class_id,cid]
        path = ((ROOT if item.get('local') else OUT)/item['path']).relative_to(ROOT).as_posix()
        sha256 = digest(ROOT/path)
        if item['original_sha256'] in hashes or commons_key(item['source_url']) in previous_titles:
            rejected.append(dict(id=cid,class_id=class_id,reason='same source or SHA-256'))
            continue
        phash = int.from_bytes(fingerprint(crop({'path':path})), 'big')
        duplicate = next((other for code,other in known if (phash^code).bit_count()<=5), None)
        if duplicate:
            rejected.append(dict(id=cid,class_id=class_id,reason='near duplicate',duplicate=duplicate))
            continue
        bbox = item.get('bbox')
        if xyxy:
            x1,y1,x2,y2 = map(float,xyxy.split())
            assert 0<=x1<x2<=1 and 0<=y1<y2<=1
            bbox = [(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1]
        entry = dict(id='round2_commons_'+cid,path=path,sha256=sha256,bbox=bbox,class_id=class_id,
                     group=author_group(item['author']),source_url=item['source_url'],license=item['license'],
                     author=item['author'],license_url=item['license_url'],source_bytes_sha256=item['original_sha256'],
                     image_url=item['image_url'],downloaded_url=item.get('downloaded_url',item['image_url']),
                     download_kind=item.get('download_kind','original'),commons_sha1=item.get('commons_sha1'),
                     source_version=item['version'],review=note,
                     acquisition='existing_local_candidate' if item.get('local') else 'downloaded_commons')
        w,h = crop(entry).size
        if min(w,h)<72 or w*h<12000:
            rejected.append(dict(id=cid,class_id=class_id,reason='crop too small',size=[w,h]))
            continue
        hashes.add(item['original_sha256'])
        known.append((phash,path))
        previous_titles.add(commons_key(item['source_url']))
        reviewed.append(entry)

    groups = defaultdict(list)
    for r in reviewed:
        groups[r['group']].append(r)
    split_names = ('train','valid','test')
    split_goals = (.60,.20,.20)
    totals = Counter(r['class_id'] for r in reviewed)
    class_groups = defaultdict(set)
    for r in reviewed:
        class_groups[r['class_id']].add(r['group'])
    counts = Counter((r['class_id'],r['split']) for r in base if r.get('author'))
    for group, rows in sorted(groups.items(),key=lambda x:(x[0] not in authors,-len(x[1]),x[0])):
        ids = Counter(r['class_id'] for r in rows)
        def score(split):
            return sum(weight * ((counts[cid,split]==0)*2 + goal +
                       (.15 if split=='test' and len(class_groups[cid])==2 else 0) -
                       counts[cid,split]/max(1,totals[cid])) for cid,weight in ids.items()
                       for goal in [split_goals[split_names.index(split)]])
        split = authors[group] if group in authors else max(split_names,key=score)
        for r in rows:
            r['split'] = split
            counts[r['class_id'],split] += 1
    all_rows = base+reviewed
    splits_by_group = defaultdict(set)
    for r in all_rows:
        splits_by_group[r['group']].add(r['split'])
    assert all(len(splits)==1 for splits in splits_by_group.values())

    fresh = []
    with np.load(BASE/'embeddings.npz',allow_pickle=False) as source:
        previous_features, text = source['X'],source['clip_text']
    timing = time.perf_counter()
    if reviewed:
        encoder = Encoder(3)
        assert np.allclose(encoder.text,text,atol=1e-5)
        cache = OUT/'cache'
        cache.mkdir(exist_ok=True)
        signature = digest(ROOT/'models/dino-clip/clip/pytorch_model.bin')+digest(
            ROOT/'models/dino-clip/clip/preprocessor_config.json')
        keys = [cache/(hashlib.sha256(json.dumps([signature,r['sha256'],r['bbox']]).encode()).hexdigest()+'.npy')
                for r in reviewed]
        pending = [(r,key) for r,key in zip(reviewed,keys,strict=True) if not key.is_file()]
        for start in range(0,len(pending),8):
            batch = pending[start:start+8]
            for (_,key), vector in zip(batch,encoder.images([crop(r) for r,_ in batch]),strict=True):
                with key.with_suffix('.part').open('wb') as stream:
                    np.save(stream,vector,allow_pickle=False)
                key.with_suffix('.part').replace(key)
        fresh = [np.load(key,allow_pickle=False) for key in keys]
    else:
        pending = []
    X = np.vstack([previous_features,np.asarray(fresh).reshape(-1,512)])
    np.savez_compressed(OUT/'embeddings.npz',X=X,clip_text=text,id=[r['id'] for r in all_rows],
                        y=[r['class_id'] for r in all_rows],split=[r['split'] for r in all_rows])
    save(OUT/'dataset.json',all_rows)
    save(OUT/'acquisition_audit.json',dict(round1_embeddings=len(base),added=len(reviewed),new_extractions=len(pending),
        added_by_origin=dict(Counter(r['acquisition'] for r in reviewed)),
        box_policy='verified image or normalized xyxy crop',duplicate_rejections=rejected,
        p_hash_max_distance=5,extraction_seconds=time.perf_counter()-timing,
        machine_ram_bytes=psutil.virtual_memory().total,clip_batch=8,cpu_threads=3,
        counts=[(cid,split,n) for (cid,split),n in sorted(counts.items())]))
    print('round1 reused',len(base),'new rows',len(reviewed),'new vectors',len(pending),flush=True)


if __name__=='__main__':
    main()
