"""Prepare a grouped, provenance-tracked YOLO14 CPU pilot from existing annotations."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
R3 = OUT.with_name('clip_cpu_bread14_round3_20261130')
sys.path.insert(0, str(R3))
from common import IDS, intake, test_scenes, validation_scenes

NAMES = ['bagel','croissant','custardcreambread','pizzabread','redbeanbread','saltbread','soboro','whitebread',
         'chocolatemuffin','painauchocolat','cinnamonroll','melonbread','eggtart','pretzel']
CLASS = dict(zip(IDS, range(14), strict=True))
DATA = OUT / 'data'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')

def normalized(source, boxes, region=None):
    x0, y0, x1, y1 = region or (0, 0, *source.size)
    box = [(c, (a+d)/2-x0, (b+e)/2-y0, d-a, e-b) for c,(a,b,d,e) in boxes]
    return source.crop((x0,y0,x1,y1)), [(CLASS[c],x/(x1-x0),y/(y1-y0),w/(x1-x0),h/(y1-y0))
                                        for c,x,y,w,h in box]

def save_image(dest, name, image, rows):
    for folder in ('images','labels'):
        (dest/folder).mkdir(parents=True,exist_ok=True)
    image.thumbnail((640,640))
    path=dest/'images'/f'{name}.jpg'
    image.save(path,quality=92)
    assert all(0 < v <= 1 for row in rows for v in row[1:]), (name,rows)
    (dest/'labels'/f'{name}.txt').write_text(''.join(
        f'{cid} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n' for cid,x,y,w,h in rows),encoding='ascii')
    return path

def object_source(row, image):
    w,h=image.size
    x,y,bw,bh=row['bbox']
    return (max(0,round((x-bw/2)*w)),max(0,round((y-bh/2)*h)),
            min(w,round((x+bw/2)*w)),min(h,round((y+bh/2)*h)))

def windows(image, box, pad=.03):
    x,y,r,b=box
    d=max(1,round(min(r-x,b-y)*pad))
    return (max(0,x-d),max(0,y-d),min(image.width,r+d),min(image.height,b+d))

def group(row):
    return 'author:'+ ' '.join(row['author'].casefold().split()) if row.get('author') else row['group']

def datasets():
    if (OUT/'data_audit.json').exists():
        return read(OUT/'data_audit.json')
    raw=[r for r in read(R3/'object_manifest.json') if r['class_id'] in CLASS]
    source_rows=intake()
    independent=validation_scenes()+test_scenes()
    banned={r['sha256'] for r in independent}
    banned_groups={group(source_rows[r['id']]) for r in independent if r['id'] in source_rows}
    audited=[]
    used={}
    selected=defaultdict(list)
    pool=defaultdict(list)
    for row in raw:
        p=ROOT/row['path']
        if not p.is_file() or row['sha256'] in banned or group(row) in banned_groups:
            continue
        for key in (row['sha256'],group(row)):
            assert used.setdefault(key,row['split']) == row['split'], (key,row['id'])
        if row['bbox'] is not None:
            pool[row['split'],row['class_id']].append(row)
    rng=random.Random(20261130)
    # The same base images are used in every controlled arm. Cap old classes to curb imbalance.
    for (split,cid), rows in sorted(pool.items()):
        by_photo=defaultdict(list)
        for row in rows:
            by_photo[row['sha256']].append(row)
        photos=list(by_photo.values())
        rng.shuffle(photos)
        cap=10 if split=='train' else (5 if split=='valid' else 10)
        for same in photos[:cap]:
            row=max(same,key=lambda r:r['bbox'][2]*r['bbox'][3])
            selected[split].append(row)
    # Any public detection test must not reuse independent tray photos.
    for split,rows in selected.items():
        for i,row in enumerate(rows):
            source=ROOT/row['path']
            assert sha(source)==row['sha256']
            image=open_image(source)
            box=object_source(row,image)
            # Reviewed boxes on group photos can omit other items. Use only the boxed crop in
            # the single-object arm, and retain full frames only for reviewed multi-object data.
            region=None if row.get('kind')=='single_bread_v4' else windows(image,box)
            img,labels=normalized(image,[(row['class_id'],box)],region)
            path=save_image(DATA/split,f'single_{i:04}',img,labels)
            audited.append(dict(path=path.relative_to(OUT).as_posix(),split=split,kind='real_single_object',
                                parents=[row['id']], source=row['path'],group=group(row),sha256=row['sha256'],
                                class_ids=[row['class_id']],bbox_origin='round3_reviewed'))
    multi=defaultdict(list)
    for row in raw:
        if (row.get('kind')=='multi' and row['split']=='train' and row['bbox'] is not None
                and row['sha256'] not in banned and group(row) not in banned_groups):
            multi[row['sha256']].append(row)
    for i,rows in enumerate(multi.values()):
        if len(rows)<2:
            continue
        row=rows[0]
        source=ROOT/row['path']
        assert sha(source)==row['sha256']
        img=open_image(source)
        boxes=[(r['class_id'],object_source(r,img)) for r in rows]
        img,labels=normalized(img,boxes)
        path=save_image(DATA/'multi',f'preset_{i:04}',img,labels)
        audited.append(dict(path=path.relative_to(OUT).as_posix(),split='train',kind='real_multi_reviewed_targets',
                            parents=[r['id'] for r in rows],source=row['path'],group=group(row),sha256=row['sha256'],
                            class_ids=[r['class_id'] for r in rows],bbox_origin='round3_reviewed'))
    trays=ROOT/'experiments/yolo26_real_tray_data_20261124/reviewed_dataset_v2'
    coco=read(trays/'annotations.coco.json')
    for row in coco['images']:
        source=trays/row['file_name']
        if not source.is_file() or row['sha256'] in banned or group(row | {'group': row['session_group']}) in banned_groups:
            continue
        assert sha(source)==row['sha256']
        img=open_image(source)
        boxes=[(a['category_id'],(x,y,x+w,y+h))
               for a in coco['annotations'] if a['image_id']==row['id'] and a['category_id'] in CLASS
               for x,y,w,h in (a['bbox'],)]
        if not boxes:
            continue
        img,labels=normalized(img,boxes)
        path=save_image(DATA/'multi',f"coco_{row['id']}",img,labels)
        audited.append(dict(path=path.relative_to(OUT).as_posix(),split='train',kind='real_multi_reviewed_coco',
                            parents=[str(row['id'])],source=source.relative_to(ROOT).as_posix(),
                            group=row['session_group'],sha256=row['sha256'],class_ids=[c for c,_ in boxes],
                            bbox_origin='reviewed_dataset_v2 COCO'))
    train=selected['train']
    donors=defaultdict(list)
    for row in train:
        donors[row['class_id']].append(row)
    assert set(donors)==set(IDS)
    # Same number of supplemental frames for the copy-paste and real-tray arms.
    supplemental=sum(r['kind'].startswith('real_multi') for r in audited)
    for i in range(supplemental):
        side=416
        tray=Image.new('RGB',(side,side),[(211,207,195),(187,191,192),(232,225,211)][i%3])
        ImageDraw.Draw(tray).rounded_rectangle((11,11,404,404),radius=29,outline=(125,124,118),width=4)
        slots=[(23,25),(217,25),(23,217),(217,217)]
        labels=[]
        parents=[]
        # Include repeat and mixed layouts, touching edges, and empty synthetic trays.
        for j,(x,y) in enumerate(slots[:(0 if i%11==0 else 3+i%2)]):
            c=IDS[(i*3+(j if i%3 else 0))%len(IDS)] if i<5 else IDS[8+(i+j)%6]
            obj=rng.choice(donors[c])
            source=open_image(ROOT/obj['path'])
            cut=source.crop(object_source(obj,source))
            cut.thumbnail((184,184) if i%3 else (192,192))
            mask=Image.new('L',cut.size)
            ImageDraw.Draw(mask).ellipse((0,0,cut.width-1,cut.height-1),fill=255)
            x+=(192-cut.width)//2 if i%3 else 0
            y+=(192-cut.height)//2 if i%3 else 0
            tray.paste(cut,(x,y),mask)
            labels.append((CLASS[c],(x+cut.width/2)/side,(y+cut.height/2)/side,cut.width/side,cut.height/side))
            parents.append(obj['id'])
        path=save_image(DATA/'paste',f'copy_{i:04}',tray,labels)
        audited.append(dict(path=path.relative_to(OUT).as_posix(),split='train',kind='synthetic_copy_paste',parents=parents,
                            class_ids=[IDS[r[0]] for r in labels],bbox_origin='synthetic placement'))
    owner={}
    for row in audited:
        for key in ('sha256','group'):
            if key in row:
                assert owner.setdefault(row[key],row['split'])==row['split'],row
    base=DATA/'train/images'
    val=DATA/'valid/images'
    heldout=DATA/'test/images'
    for variant in ('single','mosaic','paste','multi'):
        extra=[(DATA/variant/'images').as_posix()] if variant in ('paste','multi') else []
        cfg=dict(path=DATA.as_posix(), train=[base.as_posix(),*extra], val=val.as_posix(),
                 test=heldout.as_posix(), names=dict(enumerate(NAMES)))
        (OUT/f'{variant}.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf8')
    with (ROOT/'products.csv').open(encoding='utf-8-sig',newline='') as f:
        products={int(r['class_id']):r for r in csv.DictReader(line for line in f if line.strip())}
    payload=dict(operating_class_mapping=[dict(yolo_class_id=i, name=NAMES[i],catalog_class_id=c,
                         product=products[c]['name'], price=int(products[c]['price'])) for i,c in enumerate(IDS)],
                 independent_trays=[dict(id=r['id'],sha256=r['sha256'],path=r['path']) for r in independent],
                 counts=dict(Counter(r['split']+'/'+r['kind'] for r in audited)),
                 box_counts={str(c):dict(Counter(r['split']+'/'+r['kind'] for r in audited for n in r['class_ids'] if n==c)) for c in IDS},
                 records=audited)
    dump(OUT/'data_audit.json',payload)
    return payload

if __name__=='__main__':
    print(datasets()['counts'])

