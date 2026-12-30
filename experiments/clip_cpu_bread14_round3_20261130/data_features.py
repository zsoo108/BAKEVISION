"""Reuse frozen embeddings and extract visually reviewed object crops and training augmentation."""
import argparse
import random
from collections import Counter, defaultdict
from math import ceil, floor

from common import (IDS, INTAKE, OUT, R2, ROOT, Encoder, crop, digest, intake, read, save,
                    test_scenes, validation_scenes)
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

TECHNIQUES=('rotate','brightness_contrast','scale','background','perspective','copy_paste')
SUBSET=set(IDS)-set(range(8))

def author_group(row):
    if row.get('author'):
        return 'author:'+ ' '.join(row['author'].casefold().split())
    return row['group']

def split_new(groups, older):
    locked={author_group(r):r['split'] for r in older}
    splits=('train','valid','test')
    ratio=(.65,.17,.18)
    order=sorted(groups)
    members={g:{r['class_id'] for r in groups[g]} for g in order}
    totals=Counter(k for labels in members.values() for k in labels)
    rng=random.Random(20261130)
    best=None
    for _ in range(800):
        assigned=dict(zip(order,rng.choices(splits,weights=ratio,k=len(order)),strict=True))
        assigned.update({g:locked[g] for g in order if g in locked})
        counts=Counter((k,assigned[g]) for g,labels in members.items() for k in labels)
        cost=sum(10*(counts[k,s]==0) + abs(counts[k,s]-totals[k]*r)/totals[k]
                 for k in totals for s,r in zip(splits,ratio,strict=True))
        if best is None or cost<best[0]:
            best=(cost,assigned)
    return best[1]

def prepare():
    archive = np.load(R2/'embeddings.npz',allow_pickle=False)
    prior=read(R2/'dataset.json')
    assert np.array_equal(archive['id'],[r['id'] for r in prior])
    assert np.array_equal(archive['y'],[r['class_id'] for r in prior])
    assert np.array_equal(archive['split'],[r['split'] for r in prior])
    indices=[i for i,r in enumerate(prior) if r['class_id'] in IDS]
    older=[prior[i] for i in indices]

    blocked_shas={r['sha256'] for r in validation_scenes()+test_scenes()}
    blocked_groups={intake()[r['id']]['group'] for r in validation_scenes()}
    blocked_groups.update(author_group(r) for r in intake().values() if r['kind']=='eval')
    manual=read(OUT/'reviewed_crops.json')
    groups=defaultdict(list)
    for photo in intake().values():
        cid=photo['class_id']
        if (cid not in SUBSET or photo['kind']=='eval' or photo['sha256'] in blocked_shas
                or photo['group'] in blocked_groups):
            continue
        if photo['kind']=='single':
            boxes=[None]
        else:
            boxes=manual.get(photo['id'],[])
        if not boxes:
            continue
        assert digest(ROOT/photo['saved_path'])==photo['sha256']
        for j,box in enumerate(boxes):
            if box:
                a,b,c,d=np.array(box)/[196,145,196,145]
                assert 0<=a<c<=1 and 0<=b<d<=1
                box=[(a+c)/2,(b+d)/2,c-a,d-b]
            groups[photo['group']].append(dict(id=f"new:{photo['id']}:{j}",class_id=cid,
                group=photo['group'],path=photo['saved_path'],sha256=photo['sha256'],bbox=box,kind=photo['kind']))
    assignment=split_new(groups,prior)
    newer=[{**row,'split':assignment[group]} for group,rows in groups.items() for row in rows]
    combined=older+newer
    provenance={}
    for row in combined:
        for key in (row['sha256'],author_group(row)):
            assert provenance.setdefault(key,row['split'])==row['split'],(key,row['id'])
        assert row['sha256'] not in blocked_shas
    save(OUT/'object_manifest.json',combined)
    return combined,newer,archive['X'][indices],archive['clip_text']

def foreground(image, size):
    source=ImageOps.contain(image,(size,size),Image.Resampling.LANCZOS)
    mask=Image.new('L',source.size)
    draw=ImageDraw.Draw(mask)
    w,h=source.size
    draw.ellipse((max(0,w*.015),max(0,h*.015),w*.985,h*.985),fill=255)
    return source,mask.filter(ImageFilter.GaussianBlur(max(1,min(w,h)/28)))

def transform(image, technique, index):
    image=ImageOps.fit(image,(224,224),Image.Resampling.LANCZOS)
    color=(183,174,157) if index%2 else (224,219,199)
    if technique=='rotate':
        return image.rotate((-1)**index*(8+index%9),Image.Resampling.BICUBIC,fillcolor=color)
    if technique=='brightness_contrast':
        return ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(.82+index%5*.09)).enhance(1.14 if index%2 else .91)
    if technique=='scale':
        canvas=Image.new('RGB',(224,224),color)
        small=ImageOps.contain(image,(174+index%5*7,174+index%5*7))
        canvas.paste(small,((224-small.width)//2,(224-small.height)//2))
        return canvas
    if technique=='background':
        canvas=Image.new('RGB',(224,224),color)
        content,mask=foreground(image,190)
        canvas.paste(content,(17,17),mask)
        return canvas
    return image.transform((224,224),Image.Transform.PERSPECTIVE,
        (1,.035*(-1)**index,0,.025,1,0,.00024*(-1)**index,.00016),Image.Resampling.BICUBIC,fillcolor=color)

def augment(rows):
    rng=random.Random(20261130)
    indices=defaultdict(list)
    for i,r in enumerate(rows):
        if r['class_id'] in SUBSET and r['split']=='train':
            indices[r['class_id']].append(i)
    chosen=[]
    for label,items in sorted(indices.items()):
        rng.shuffle(items)
        seen=set()
        for i in items:
            if rows[i]['sha256'] not in seen and len(seen)<10:
                chosen.append(i)
                seen.add(rows[i]['sha256'])
    assert len(chosen)>=12
    for technique in TECHNIQUES[:-1]:
        for j,i in enumerate(chosen):
            yield technique,rows[i]['class_id'],[rows[i]['id']],transform(crop(rows[i]),technique,j)
    for start in range(0,len(chosen),3):
        trio=chosen[start:start+3]
        canvas=Image.new('RGB',(420,230),(204,199,184))
        for x,y in ((2,2),(6,6),(10,10)):
            ImageDraw.Draw(canvas).rounded_rectangle((x,y,419-x,229-y),radius=14,outline=(120+x,114+x,95+x),width=3)
        regions=[]
        for j,i in enumerate(trio):
            image,mask=foreground(crop(rows[i]),135)
            x,y=(20+j*124,32+(j%2)*28)
            canvas.paste(image,(x,y),mask)
            regions.append((max(0,x-13),max(0,y-13),min(420,x+image.width+13),min(230,y+image.height+13)))
        canvas.save(OUT/'synthetic_trays'/f'{start//3:03}.jpg',quality=91)
        for i,b in zip(trio,regions,strict=True):
            yield 'copy_paste',rows[i]['class_id'],[rows[z]['id'] for z in trio],canvas.crop(b)
    for stale in (OUT/'synthetic_trays').glob('[0-9][0-9][0-9].jpg'):
        if int(stale.stem)>=(len(chosen)+2)//3:
            stale.unlink()

def main():
    features=OUT/'real_features.npz'
    geometry_fields=('id','path','sha256','bbox')
    previous=read(OUT/'object_manifest.json') if features.exists() else None
    manifest,new,base,text=prepare()
    encoder=Encoder(3)
    assert np.allclose(encoder.text,text,atol=1e-5)
    ids=[r['id'] for r in manifest]
    geometry=lambda rows:[tuple(r[k] for k in geometry_fields) for r in rows]
    if previous is not None and geometry(previous)==geometry(manifest):
        with np.load(features,allow_pickle=False) as cached:
            assert np.array_equal(cached['id'],ids) and np.array_equal(cached['X'][:len(base)],base)
            X=cached['X']
    else:
        fresh=[]
        for start in range(0,len(new),8):
            fresh.extend(encoder.images([crop(r) for r in new[start:start+8]]))
        X=np.concatenate((base,np.asarray(fresh).reshape(-1,512)))
    np.savez_compressed(OUT/'real_features.npz',X=X,clip_text=text,y=[r['class_id'] for r in manifest],
                        split=[r['split'] for r in manifest],id=ids,reused=len(base))
    print('real',X.shape,'cached from round two',len(base),'new',len(new),flush=True)
    (OUT/'synthetic_trays').mkdir(exist_ok=True)
    records=[]
    embeddings=[]
    pending=[]
    for technique,label,parents,image in augment(manifest):
        records.append(dict(technique=technique,class_id=label,parents=parents,split='train'))
        pending.append(image)
        if len(pending)==8:
            embeddings.extend(encoder.images(pending))
            pending.clear()
    if pending:
        embeddings.extend(encoder.images(pending))
    save(OUT/'augmentation_manifest.json',records)
    np.savez_compressed(OUT/'augmented_features.npz',X=np.asarray(embeddings),y=[r['class_id'] for r in records],
                        technique=[r['technique'] for r in records])
    print('augmentation',Counter(r['technique'] for r in records),flush=True)

if __name__=='__main__':
    main()
