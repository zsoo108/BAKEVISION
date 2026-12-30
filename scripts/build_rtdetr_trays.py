"""Prepare masks and compose train-only trays in the grouped dataset."""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from scripts.build_rtdetr_dataset import NAMES, OUT, write_json
from scripts.synthetic_tray_pilot import SIZE, connected, render_tray


def mask_candidates(rows):
    rng=random.Random(726)
    folder=OUT/'mask_candidates'
    folder.mkdir(exist_ok=True)
    sheet=Image.new('RGB',(920,8*132),'#20242a')
    draw=ImageDraw.Draw(sheet)
    entries={}
    for cls in range(8):
        pool=[r for r in rows if r['split']=='train' and r['cls']==cls]
        rng.shuffle(pool)
        pool.sort(key=lambda r: any(not .025<=v<=.975 for v in (
            r['box'][0]-r['box'][2]/2,r['box'][1]-r['box'][3]/2,
            r['box'][0]+r['box'][2]/2,r['box'][1]+r['box'][3]/2)))
        picked=[]
        seen=set()
        for row in pool:
            if row['group'] not in seen:
                seen.add(row['group'])
                picked.append(row)
            if len(picked)==8:
                break
        if len(picked)<8:
            picked.extend([r for r in pool if r['id'] not in {p['id'] for p in picked}][:8-len(picked)])
        for j,row in enumerate(picked):
            key=f'{cls}-{j}'
            cx,cy,bw,bh=row['box']
            bounds=[round(v*640) for v in (cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2)]
            x1,y1,x2,y2=bounds
            if min(x1,y1,640-x2,640-y2)<4:
                entries[key]=dict(source=row['id'],class_id=cls,eligible=False,reason='Source box near image boundary')
                continue
            with Image.open(row['source']) as src:
                left,top=max(0,x1-22),max(0,y1-22)
                roi=np.asarray(src.convert('RGB').crop((left,top,min(640,x2+22),min(640,y2+22))))
            bmp=np.zeros(roi.shape[:2],np.uint8)
            cv2.grabCut(cv2.cvtColor(roi,cv2.COLOR_RGB2BGR),bmp,(x1-left,y1-top,x2-x1,y2-y1),None,None,3,cv2.GC_INIT_WITH_RECT)
            initial=np.uint8((bmp==1)|(bmp==3))
            previous=connected(initial)
            # Preserve internal holes and shave rim pixels instead of filling the outer contour.
            _, labels, stats, _=cv2.connectedComponentsWithStats(initial)
            alpha=(labels==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8) if len(stats)>1 else initial
            alpha=cv2.morphologyEx(alpha,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            if cls==7:
                # Keep warm bread pixels; translucent or blue/gray plastic is not an object.
                hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)
                alpha &= ((hsv[:,:,0]<=36)&(hsv[:,:,1]>=58)&(hsv[:,:,2]>=43)).astype(np.uint8)
                _, labels, stats, _=cv2.connectedComponentsWithStats(alpha)
                alpha=(labels==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8) if len(stats)>1 else alpha
            alpha=cv2.erode(alpha,np.ones((3,3),np.uint8),iterations=2)
            result=Image.fromarray(np.dstack((roi,alpha*255)))
            box=result.getchannel('A').getbbox()
            eligible=box is not None and float(alpha.sum()) / max(1,float((previous>0).sum())) >= (.20 if cls==7 else .72)
            entries[key]=dict(source=row['id'],class_id=cls,eligible=eligible,
                              old_pixels=int((previous>0).sum()),new_pixels=int(alpha.sum()),
                              reason=None if eligible else 'Empty or excessive foreground loss')
            if eligible:
                result.crop(box).save(folder/f'{key}.png')
            x,y=j*115,cls*132
            draw.text((x+2,y+3),f'{key} old / new',fill='white')
            for index,mask in enumerate((previous,alpha*255)):
                tile=Image.new('RGB',(roi.shape[1],roi.shape[0]),'#526170')
                tile.paste(Image.fromarray(roi),mask=Image.fromarray(mask))
                tile.thumbnail((55,105))
                sheet.paste(tile,(x+index*57,y+20))
    sheet.save(OUT/'mask_before_after.png')
    write_json(OUT/'mask_candidates.json',entries)


def make_trays(rows):
    sources={r['id']:r for r in rows}
    candidates=json.loads((OUT/'mask_candidates.json').read_text())
    approval=json.loads((OUT/'mask_review.json').read_text(encoding='utf-8-sig'))
    pool=[[] for _ in NAMES]
    for key,candidate in candidates.items():
        if key in approval['selected']:
            assert candidate['eligible'] and sources[candidate['source']]['split']=='train'
            pool[candidate['class_id']].append(key)
        else:
            candidate['exclusion']=approval.get('reasons',{}).get(key,'Not selected after mask review')
    write_json(OUT/'mask_candidates.json',candidates)
    active_classes=[cls for cls,keys in enumerate(pool) if keys]
    assert len(active_classes)>=6, [len(v) for v in pool]
    rng=random.Random(918)
    uses=Counter()
    # Relative sizes are prototype estimates, in the absence of measured SKUs.
    reference=(1.0,1.24,.91,1.43,.89,1.05,.94,1.34)
    scenes=[]
    sheet=Image.new('RGB',(900,507))
    w,h=SIZE
    for number in range(174):
        n=2+number%5 if number<150 else 0
        classes=[active_classes[(number//7)%len(active_classes)]]*n if number%7==0 else rng.sample(active_classes,n)
        if n and number%11==0 and number%7:
            classes[-1]=classes[0]
        objects=[]
        placed=[]
        occupied=np.zeros((h,w),bool)
        canvas=render_tray(rng,number)
        if not n and number%2:
            pen=ImageDraw.Draw(canvas)
            pen.line([(160,140),(318,345),(343,370)],fill='#50565a',width=13)
            pen.line([(186,123),(326,331),(343,370)],fill='#74797b',width=11)
        allow_overlap=number%3==0 and n>=3
        for cls in classes:
            limited=[key for key in pool[cls] if key not in {o['mask'] for o in objects}]
            key=min(limited or pool[cls],key=lambda k:(uses[k],rng.random()))
            asset=Image.open(OUT/'mask_candidates'/f'{key}.png').convert('RGBA')
            asset=asset.rotate(rng.uniform(-75,75),resample=Image.Resampling.BICUBIC,expand=True)
            asset=asset.crop(asset.getchannel('A').getbbox())
            factor=reference[cls]*rng.uniform(.88,1.12)*(165 if n<=4 else 140)/max(asset.size)
            for shrink in (1,.84,.70,.56,.44,.34):
                scaled=asset.resize(tuple(max(1,round(v*factor*shrink)) for v in asset.size),Image.Resampling.LANCZOS)
                a=scaled.getchannel('A')
                bw,bh=scaled.size
                footprint=np.asarray(a)>=128
                for _ in range(180):
                    x,y=rng.randint(66,w-68-bw),rng.randint(55,h-68-bh)
                    dest=occupied[y:y+bh,x:x+bw]
                    overlap=int(np.count_nonzero(footprint&dest))
                    limit=.085*min(int(footprint.sum()),min((o['pixels'] for o in objects),default=10**8)) if allow_overlap else 0
                    if overlap<=limit and (not overlap or all(
                            obj['occluded_pixels']+np.count_nonzero(footprint&mask[y:y+bh,x:x+bw])
                            <=.085*obj['pixels'] for obj,mask in zip(objects,placed))):
                        break
                else:
                    continue
                break
            else:
                raise RuntimeError(f'No placement for {number}')
            alpha=Image.fromarray(footprint.astype(np.uint8)*255)
            bounds=alpha.getbbox()
            rgb=ImageEnhance.Brightness(scaled.convert('RGB')).enhance(rng.uniform(.76,1.18))
            shade=Image.new('L',SIZE)
            shade.paste(alpha,(x+4,y+6))
            canvas.paste('black',mask=shade.filter(ImageFilter.GaussianBlur(5)).point(lambda v:round(v*.29)))
            canvas.paste(rgb,(x,y),a)
            dest |= footprint
            full_mask=np.zeros((h,w),bool)
            full_mask[y:y+bh,x:x+bw]=footprint
            for obj,mask in zip(objects,placed):
                obj['occluded_pixels']+=int(np.count_nonzero(mask&full_mask))
            placed.append(full_mask)
            row=sources[candidates[key]['source']]
            x1,y1,x2,y2=bounds
            objects.append(dict(cls=cls,source=row['id'],group=row['group'],mask=key,overlap_pixels=overlap,occluded_pixels=0,
                                fit_scale=shrink,
                                pixels=int(footprint.sum()),bbox=[x+x1,y+y1,x2-x1,y2-y1]))
            uses[key]+=1
        stem=f'synthetic_{number:03d}'
        image=f'train/images/{stem}.jpg'
        label=f'train/labels/{stem}.txt'
        canvas.save(OUT/image,quality=94)
        (OUT/label).write_text(''.join(f"{o['cls']} {(x+bw/2)/w:.8f} {(y+bh/2)/h:.8f} {bw/w:.8f} {bh/h:.8f}\n"
                                        for o in objects for x,y,bw,bh in [o['bbox']]),encoding='utf-8')
        scenes.append(dict(id=stem,split='train',kind='synthetic_tray' if n else 'synthetic_background',
                           image=image,yolo=label,background_origin='procedural project code; no third-party asset',
                           objects=objects))
        if number in (0,11,23,37,49,61,74,86,98,112,153,167):
            overlay=canvas.copy()
            pen=ImageDraw.Draw(overlay)
            for o in objects:
                x,y,bw,bh=o['bbox']
                pen.rectangle((x,y,x+bw,y+bh),outline='#32ff86',width=2)
                pen.text((x+2,y+2),NAMES[o['cls']],fill='white',stroke_width=2,stroke_fill='black')
            pen.text((15,10),stem,fill='white',stroke_width=2,stroke_fill='black')
            idx=(0,11,23,37,49,61,74,86,98,112,153,167).index(number)
            sheet.paste(overlay.resize((225,169)),(idx%4*225,idx//4*169))
    sheet.save(OUT/'tray_examples.png')
    write_json(OUT/'manifest.json',dict(real=rows,synthetic=scenes,mask_use=uses))


def export_and_validate():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    sources={r['id']:r for r in manifest['real']}
    metrics={}
    categories=[dict(id=i,name=name,supercategory='bread') for i,name in enumerate(NAMES)]
    for split in ('train','valid','test'):
        rows=[r for r in manifest['real']+manifest['synthetic'] if r['split']==split]
        images,annotations=[],[]
        hist=Counter()
        for index,row in enumerate(rows,1):
            with Image.open(OUT/row['image']) as photo:
                w,h=photo.size
            lines=(OUT/row['yolo']).read_text(encoding='utf-8-sig').splitlines()
            assert len(lines)==(len(row['objects']) if 'objects' in row else 1)
            images.append(dict(id=index,file_name=row['image'],width=w,height=h,origin=row['kind']))
            for i,line in enumerate(lines):
                c,cx,cy,bw,bh=map(float,line.split())
                box=[(cx-bw/2)*w,(cy-bh/2)*h,bw*w,bh*h]
                x,y,bw,bh=box
                assert all(map(math.isfinite,box)) and c==int(c) and 0<=c<8
                assert x>=-1e-5 and y>=-1e-5 and bw>0 and bh>0 and x+bw<=w+1e-5 and y+bh<=h+1e-5
                if 'objects' in row:
                    obj=row['objects'][i]
                    source=sources[obj['source']]
                    assert split==source['split']=='train' and obj['group']==source['group'] and c==obj['cls']==source['cls']
                    assert max(abs(a-b) for a,b in zip(box,obj['bbox']))<1e-4
                else:
                    assert c==row['cls']
                x,y=max(x,0),max(y,0)
                bw,bh=min(bw,w-x),min(bh,h-y)
                annotations.append(dict(id=len(annotations)+1,image_id=index,category_id=int(c),
                                        bbox=[x,y,bw,bh],area=bw*bh,iscrowd=0))
                hist[int(c)]+=1
        assert {p.relative_to(OUT).as_posix() for p in (OUT/split/'images').iterdir()}=={r['image'] for r in rows}
        assert {p.relative_to(OUT).as_posix() for p in (OUT/split/'labels').iterdir()}=={r['yolo'] for r in rows}
        out=OUT/f'{split}.coco.json'
        write_json(out,dict(images=images,annotations=annotations,categories=categories))
        data=json.loads(out.read_text(encoding='utf-8'))
        image_ids={im['id'] for im in data['images']}
        class_ids={category['id'] for category in data['categories']}
        assert len(image_ids)==len(images) and class_ids==set(range(8))
        assert len({a['id'] for a in data['annotations']})==len(annotations)
        assert all(a['image_id'] in image_ids and a['category_id'] in class_ids for a in data['annotations'])
        metrics[split]=dict(images=len(images),objects=len(annotations),mix=Counter(row['kind'] for row in rows),classes=hist)
    write_json(OUT/'integrity.json', metrics)
    print(metrics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['masks','compose','verify'])
    phase=parser.parse_args().phase
    if phase=='verify':
        export_and_validate()
    else:
        rows=json.loads((OUT/'real_manifest.json').read_text(encoding='utf-8'))
        (mask_candidates if phase=='masks' else make_trays)(rows)
