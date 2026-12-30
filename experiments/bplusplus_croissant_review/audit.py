import csv, json, hashlib, re, math
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw
import cv2
import numpy as np

ROOT=Path('experiments/bplusplus_external_data/Croissant.v1i.yolov11')
OUT=Path('experiments/bplusplus_croissant_review')
OLD=Path('artifacts/rtdetr_bread_dataset_v1')
def fingerprint(im):
    arr=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
    block=cv2.dct(arr)[:8,:8].flatten()[1:]
    return sum(int(v>np.median(block))<<i for i,v in enumerate(block))

refs=[]
for row in json.loads((OLD/'manifest.json').read_text(encoding='utf-8'))['real']:
    path=Path(row['source'])
    with Image.open(path) as im:
        refs.append((row['id'],row['split'],row['sha256'],fingerprint(im)))
rows=[]
for split in ('train','valid','test'):
    images={p.stem:p for p in (ROOT/split/'images').glob('*.jpg')}
    labels={p.stem:p for p in (ROOT/split/'labels').glob('*.txt')}
    assert images.keys()==labels.keys()
    for stem,p in sorted(images.items()):
        pts=[]
        with Image.open(p) as im:
            assert im.format=='JPEG'
            w,h=im.size
            ph=fingerprint(im)
        errors=[]
        polygons=[]
        for line in labels[stem].read_text().splitlines():
            fields=line.split()
            if not fields: continue
            try:
                assert fields[0]=='0' and len(fields)>=7 and len(fields)%2==1
                coords=list(map(float,fields[1:]))
                assert all(math.isfinite(x) and 0<=x<=1 for x in coords)
                x,y=coords[::2],coords[1::2]
                contour=np.array(list(zip(x,y)),np.float32)
                assert cv2.contourArea(contour)>0
                pts.append([min(x)*w,min(y)*h,max(x)*w,max(y)*h])
                polygons.append(list(zip(x,y)))
            except (ValueError,AssertionError): errors.append('invalid_polygon')
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        hits=[f'{i}:{s}:{(q^ph).bit_count()}' for i,s,d,q in refs if d==sha or (q^ph).bit_count()<=5]
        group=stem.split('_jpg.rf.')[0].split('-')[0]
        rows.append(dict(path=str(p),split=split,group=group,sha256=sha,phash=ph,width=w,height=h,boxes=pts,errors=errors,old_matches=hits))
for i,r in enumerate(rows):
    r['external_matches']=[j for j,q in enumerate(rows) if i!=j and (r['sha256']==q['sha256'] or (r['phash']^q['phash']).bit_count()<=5)]
for page in range((len(rows)+47)//48):
    sheet=Image.new('RGB',(1200,720),'white')
    pen=ImageDraw.Draw(sheet)
    for n,r in enumerate(rows[page*48:(page+1)*48]):
        with Image.open(r['path']) as im:
            im=im.convert('RGB')
        im.thumbnail((148,98))
        x,y=n%8*150,n//8*120
        sheet.paste(im,(x,y))
        for l,t,rr,b in r['boxes']:
            pen.rectangle((x+l*im.width/r['width'],y+t*im.height/r['height'],x+rr*im.width/r['width'],y+b*im.height/r['height']),outline='cyan',width=1)
        pen.text((x,y+98),f'{page*48+n} {r["group"]} x{len(r["boxes"])}',fill='black')
    sheet.save(OUT/f'review_{page}.jpg',quality=88)
(OUT/'audit.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
print(Counter(r['split'] for r in rows),Counter(len(r['boxes']) for r in rows),Counter((r['width'],r['height']) for r in rows),sum(bool(r['errors']) for r in rows),sum(bool(r['old_matches']) for r in rows),sum(bool(r['external_matches']) for r in rows))
print('groups',len({r['group'] for r in rows}),sum(len({r['split'] for r in rows if r['group']==g})>1 for g in {r['group'] for r in rows}))
