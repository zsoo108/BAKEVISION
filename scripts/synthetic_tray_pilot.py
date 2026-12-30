"""Offline mask comparison and labeled synthetic trays for visual QA."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from scripts.audit_rtdetr_dataset import NAMES

ROOT = Path('data/bread/train')
OUT = Path('artifacts/rtdetr_synthetic_tray_pilot')
SIZE = (720, 540)


def write_json(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def connected(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count == 1:
        return np.zeros_like(mask, dtype=np.uint8)
    main = (labels == 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8)
    main = cv2.morphologyEx(main, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(main, contours, -1, 1, cv2.FILLED)
    return main*255


def extract(path, box):
    image = Image.open(path).convert('RGB')
    cx,cy,bw,bh = box
    w,h = image.size
    x1,y1,x2,y2 = (round(v) for v in ((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h))
    pad = 32
    left,top,right,bottom = max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad)
    roi = np.array(image.crop((left,top,right,bottom)))
    rh,rw = roi.shape[:2]
    x1,y1,x2,y2 = max(1,x1-left),max(1,y1-top),min(rw-1,x2-left),min(rh-1,y2-top)
    bgr = cv2.cvtColor(roi,cv2.COLOR_RGB2BGR)
    rect_mask = np.zeros((rh,rw), np.uint8)
    cv2.grabCut(bgr,rect_mask,(x1,y1,x2-x1,y2-y1),None,None,4,cv2.GC_INIT_WITH_RECT)
    grab = connected((rect_mask==1)|(rect_mask==3))
    lab = cv2.cvtColor(roi,cv2.COLOR_RGB2LAB).astype(np.float32)
    outside = np.ones((rh,rw),bool)
    outside[y1:y2,x1:x2] = False
    distance = np.linalg.norm(lab-np.median(lab[outside],axis=0),axis=2)
    # Light, fairly uniform paper is the source background in these candidates.
    cutoff = max(25.0,float(np.percentile(distance[outside],85)))
    color = connected((distance>=cutoff)&~outside)
    touches_image_edge = left==0 or top==0 or right==w or bottom==h
    return Image.fromarray(roi), {'grabcut':grab,'color':color}, touches_image_edge


def prepare():
    indexed = [[] for _ in NAMES]
    for label in sorted((ROOT/'labels').glob('*.txt')):
        cls,*box = map(float,label.read_text(encoding='utf-8-sig').split())
        photo = (ROOT/'images'/label.name).with_suffix('.jpg')
        indexed[int(cls)].append((photo,box))
    rng = random.Random(273)
    rows = []
    preview = Image.new('RGB',(840,8*160),'#20242a')
    draw = ImageDraw.Draw(preview)
    for cls,choices in enumerate(indexed):
        for j,(path,box) in enumerate(sorted(rng.sample(choices,4))):
            idx = f'{cls}-{j}'
            roi,masks,edge = extract(path,box)
            draw.text((j*210+3,cls*160+3),f'{idx} {NAMES[cls]}',fill='white')
            tiles = [roi]
            stats = {}
            for name,mask in masks.items():
                alpha = Image.fromarray(mask)
                rgba = roi.copy().convert('RGBA')
                rgba.putalpha(alpha)
                rgba.save(OUT/'masks'/f'{idx}_{name}.png')
                swatch = Image.new('RGB',roi.size,'#4b5264')
                swatch.paste(roi,mask=alpha)
                tiles.append(swatch)
                stats[name] = dict(fraction=float((mask>0).mean()),bounds=alpha.getbbox())
            for k,tile in enumerate(tiles):
                tile.thumbnail((66,135))
                preview.paste(tile,(j*210+k*70,cls*160+22))
            source = re.search(r'(WIN_\d{8}_\d{2}_\d{2}_\d{2}_Pro)_mp4-\d+',path.name,re.I)
            rows.append(dict(id=idx,cls=cls,source=str(path),source_group=source[1] if source else path.name.split('.rf.')[0],
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),roi_at_image_edge=edge,masks=stats))
    preview.save(OUT/'mask_comparison.png')
    write_json('candidates.json',rows)


def render_tray(rng, variant):
    w,h = SIZE
    canvas = Image.new('RGB',SIZE,('#ae9682','#7c888f','#9a8073')[variant%3])
    layer = Image.new('RGBA',SIZE)
    shadow = ImageDraw.Draw(layer)
    shadow.rounded_rectangle((31,36,w-24,h-18),32,fill=(0,0,0,95))
    canvas.paste('black',mask=layer.getchannel('A').filter(ImageFilter.GaussianBlur(12)))
    draw = ImageDraw.Draw(canvas)
    tones = (('#393b40','#4b4d52'),('#b8b6ab','#d6d2c7'),('#514139','#6a564a'))
    rim,inside = tones[variant%3]
    draw.rounded_rectangle((32,24,w-34,h-29),30,fill=rim,outline='#252328',width=3)
    draw.rounded_rectangle((46,38,w-48,h-45),26,fill=inside)
    if variant%2==0:
        draw.polygon([(65,60),(w-77,66),(w-67,h-66),(72,h-60)],fill='#ded2b9')
    arr=np.asarray(canvas).astype(np.float32)
    yy,xx=np.mgrid[:h,:w]
    gradient=(1+(xx/w-.5)*rng.uniform(-.23,.23)+(yy/h-.5)*rng.uniform(-.20,.20))
    noise=np.random.default_rng(rng.randrange(10000)).normal(0,1.35,(h,w))
    return Image.fromarray(np.uint8(np.clip(arr*gradient[:,:,None]+noise[:,:,None],0,255)))


def compose():
    rows={r['id']:r for r in json.loads((OUT/'candidates.json').read_text(encoding='utf-8'))}
    approved=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
    pool={cls:[key for key in approved if rows[key]['cls']==cls] for cls in range(8)}
    if not all(pool.values()):
        raise ValueError('All eight classes need a visually selected candidate')
    rng=random.Random(17)
    counts, source_counts=Counter(),Counter()
    scenes=[]
    for number,n in enumerate((2,3,4,5,6,2,3,4,5,6,4,5),1):
        classes = [0,0] if number==1 else ([5,5,5] if number==2 else rng.sample(range(8),n))
        if number==12:
            classes=[1,2,3,6,7]
        canvas=render_tray(rng,number)
        cols=3 if n>=5 else 2
        grid_rows=(n+cols-1)//cols
        annotations=[]
        occupied=np.zeros((SIZE[1],SIZE[0]),bool)
        for i,cls in enumerate(classes):
            key=min(pool[cls],key=lambda k:(source_counts[k],rng.random()))
            asset=Image.open(OUT/'masks'/f'{key}_{approved[key]}.png').convert('RGBA')
            asset=asset.crop(asset.getchannel('A').getbbox())
            asset=asset.rotate(rng.uniform(-42,42),resample=Image.Resampling.BICUBIC,expand=True)
            cw,ch=580/cols,400/grid_rows
            scale=min(cw/asset.width,ch/asset.height)*rng.uniform(.65,.87)
            asset=asset.resize((max(1,round(asset.width*scale)),max(1,round(asset.height*scale))),Image.Resampling.LANCZOS)
            alpha=asset.getchannel('A').point(lambda a:255 if a>=128 else 0)
            asset.putalpha(alpha.filter(ImageFilter.GaussianBlur(.45)))
            x=round(70+cw*(i%cols+.5)-asset.width/2+rng.uniform(-8,8))
            y=round(66+ch*(i//cols+.5)-asset.height/2+rng.uniform(-8,8))
            ax,ay,bx,by=alpha.getbbox()
            w,h=SIZE
            assert x>=0 and y>=0 and x+asset.width<=w and y+asset.height<=h
            footprint=np.asarray(alpha)>0
            dest=occupied[y:y+asset.height,x:x+asset.width]
            assert not np.any(dest & footprint)
            dest |= footprint
            shade=Image.new('L',SIZE)
            shade.paste(alpha,(x+4,y+7))
            shade=shade.filter(ImageFilter.GaussianBlur(6)).point(lambda a:round(a*.32))
            canvas.paste('black',mask=shade)
            canvas.paste(asset,(x,y),asset)
            coords=(x+ax,y+ay,x+bx,y+by)
            annotations.append(dict(cls=cls,box=coords,source_id=key,source_group=rows[key]['source_group']))
            counts[cls]+=1
            source_counts[key]+=1
        stem=f'tray_{number:02}'
        canvas.save(OUT/'images'/f'{stem}.png')
        txt=OUT/'labels'/f'{stem}.txt'
        txt.write_text(''.join(f'{a["cls"]} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n'
                               for a in annotations for x1,y1,x2,y2 in [a['box']]),encoding='utf-8')
        overlay=canvas.copy()
        draw=ImageDraw.Draw(overlay)
        lines=txt.read_text(encoding='utf-8').splitlines()
        assert len(lines)==len(annotations)==n
        for line,a in zip(lines,annotations):
            label,cx,cy,bw,bh=map(float,line.split())
            assert int(label)==a['cls']
            decoded=tuple(round(v) for v in ((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h))
            assert decoded==a['box']
            draw.rectangle(decoded,outline='#27ff91',width=2)
            draw.text(decoded[:2],NAMES[a['cls']],fill='white',stroke_width=2,stroke_fill='black')
        overlay.save(OUT/'overlays'/f'{stem}.png')
        scenes.append(dict(image=stem,origin='synthetic',split='train_candidate_only',objects=annotations))
    sheet=Image.new('RGB',(900,4*225))
    for i,scene in enumerate(scenes):
        with Image.open(OUT/'overlays'/f'{scene["image"]}.png') as src:
            sheet.paste(src.resize((300,225)),((i%3)*300,(i//3)*225))
    sheet.save(OUT/'tray_contact_sheet.png')
    write_json('manifest.json',dict(scenes=scenes,classes=counts,source_use=source_counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','compose'))
    args=parser.parse_args()
    for folder in ('masks','images','labels','overlays'):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    (prepare if args.phase=='prepare' else compose)()
