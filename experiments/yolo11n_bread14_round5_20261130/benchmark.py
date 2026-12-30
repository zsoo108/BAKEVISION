"""Evaluate fixed CPU detectors on independent trays and grouped single-object photos."""
import argparse
import csv
import sqlite3
import io
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from statistics import median

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='-1', YOLO_AUTOINSTALL='false',
                  YOLO_CONFIG_DIR=str(OUT/'ultralytics_config'))
from prepare import IDS, NAMES, R3, dump, open_image, read, test_scenes, validation_scenes

import numpy as np
import psutil
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class
from tray_compare import iou, localization
from PIL import Image

SIZES=(320,416,640)
BASELINES={'yolo11n8':ROOT/'models/best.pt','yolo26n8':ROOT/'models/yolo26n_best.pt',
           'yolo26n_dense8':ROOT/'models/yolo26n_dense_pilot_best.pt'}

def scenes():
    records=read(OUT/'data_audit.json')['records']
    cross_split=read(OUT/'leakage_audit.json')['review_candidates']
    # Drop the held-out side of a visually confirmed adjacent frame. Keep the training
    # arms' original validation data fixed and never treat the pair as independent.
    withheld={pair['other'] for pair in cross_split if pair['other_split']=='test'}
    single=[]
    for row in records:
        if row['split'] not in ('valid','test') or row['source'] in withheld:
            continue
        path=OUT/row['path']
        w,h=open_image(path).size
        values=[list(map(float,line.split())) for line in
                (path.parents[1]/'labels'/f'{path.stem}.txt').read_text().splitlines()]
        truth=[dict(class_id=IDS[int(k)],box=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
               for k,x,y,bw,bh in values]
        single.append(dict(id=row['split']+'_'+path.stem,path=str(path),truth=truth,ignore=[],
                           scope='full_visible_tray',group='single_'+row['split']))
    for row in read(OUT/'supplemental_boxes.json'):
        w,h=open_image(ROOT/row['source']).size
        single.append(dict(id=row['id'],path=row['source'],truth=[dict(class_id=row['class_id'],
                           box=[coord*side for coord,side in zip(row['xyxy_norm'],(w,h,w,h),strict=True)])],
                           ignore=[],scope='full_visible_tray',group='single_'+row['split']))
    return [*single,*validation_scenes(),*test_scenes(),*read(OUT/'stress_scenes.json')]

def infer(model, image, names, size, *, conf=.001, iou=.45, limit=100):
    result=model.predict(image,device='cpu',imgsz=size,conf=conf,iou=iou,max_det=limit,verbose=False)[0]
    rows=result.boxes.data.cpu().tolist()
    return [dict(box=b[:4],confidence=b[4],class_id=names[int(b[5])]) for b in rows],result

def webcam_replay(model, frames, names, size):
    # Mirrors a 750 ms capture timer, one in-flight request, and production annotating.
    available=0.
    cost=[]
    for at in range(20):
        tick=at*.75
        if available>tick:
            continue
        start=time.perf_counter()
        data=io.BytesIO()
        frames[at%len(frames)].save(data,format='JPEG',quality=85)
        data.seek(0)
        with Image.open(data) as uploaded:
            _,result=infer(model,uploaded.convert('RGB'),names,size,conf=.25,iou=.7,limit=300)
        result.plot(pil=True).save(io.BytesIO(),format='PNG')
        start_to_end=time.perf_counter()-start
        available=tick+start_to_end
        cost.append(start_to_end)
    return dict(seconds=median(cost), fps=len(cost)/15.,accepted=len(cost), offered=20)

def run_yolo(tag,sizes,groups):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    path = BASELINES[tag] if tag in BASELINES else OUT/'runs'/tag/'weights/best.pt'
    model=YOLO(str(path))
    raw_names=list(model.names.values())
    n=len(raw_names)
    assert raw_names==NAMES[:n],(tag,raw_names)
    ids=IDS[:n]
    proc=psutil.Process()
    peak=[proc.memory_info().rss]
    stop=threading.Event()
    def sample():
        while not stop.wait(.05):
            peak[0]=max(peak[0],proc.memory_info().rss)
    watcher=threading.Thread(target=sample,daemon=True)
    watcher.start()
    try:
        for size in sizes:
            ds=[s for s in scenes() if any(s['group'].startswith(g) for g in groups)]
            tray_rows=test_scenes()
            frames=[open_image(ROOT/r['path']) for r in tray_rows[:4]]
            for frame in frames:
                frame.thumbnail((960,960))
            infer(model,frames[0],ids,size)
            predictions={}
            for row in ds:
                then=time.perf_counter()
                image=open_image(ROOT/row['path'])
                items,_=infer(model,image,ids,size)
                predictions[row['id']]=dict(items=items,seconds=time.perf_counter()-then)
            stream=webcam_replay(model,frames,ids,size) if 'old_test' in groups else None
            save_result(tag,size,ids,predictions,peak[0]/2**20,stream)
    finally:
        stop.set()
        watcher.join()

def save_result(tag,size,ids,predictions,memory,replay,source='local CPU'):
    dest=OUT/'predictions'
    dest.mkdir(exist_ok=True)
    dump(dest/f'{tag}_{size}.json',dict(model=tag,size=size,coverage=list(ids),predictions=predictions,
                peak_rss_mib=memory,replay=replay,source=source))

def saved_dino():
    # Compare the same frozen, real CPU DINO+CLIP baseline from round 3 on identical test photos.
    from evaluate import BASE
    from detect import key
    text=np.load(R3/'real_features.npz',allow_pickle=False)['clip_text']
    rows={}
    for row in test_scenes():
        old=read(R3/'detection_test'/f"{row['id']}.json")
        assert old['sha256']==row['sha256']
        r=old['runs'][key(BASE)]
        X=np.asarray(r['X'],dtype=np.float32).reshape(-1,512)
        tick=time.perf_counter()
        dots=X@text.T
        closest=dots.argmax(axis=1)
        classify=time.perf_counter()-tick
        # Existing deployment rejects excluded classes. Unknown boxes still count for localization.
        items=[dict(box=b,confidence=s,class_id=int(c) if c in IDS else -1) for b,s,c in
               zip(r['boxes'],r['scores'],closest,strict=True)]
        rows[row['id']]=dict(items=items,seconds=r['decode_seconds']+r['dino_seconds']+r['clip_seconds']+classify)
    save_result('dino_clip_round3_archive',0,IDS,rows,None,None,'round 3 CPU DINO and CLIP feature cache')

def detection_metrics(rows, pred, ids):
    thresholds=[.5+i*.05 for i in range(10)]
    flags, confidence, labels, truth_labels=[],[],[],[]
    for row in rows:
        truth=[t for t in row['truth'] if t['class_id'] in ids]
        truth_labels.extend(t['class_id'] for t in truth)
        used=[set() for _ in thresholds]
        for item in sorted(pred[row['id']]['items'],key=lambda p:-p['confidence']):
            c=item['class_id']
            if c not in ids:
                continue
            possible=sorted(((iou(item['box'],t['box']),j) for j,t in enumerate(truth) if t['class_id']==c),reverse=True)
            if row['ignore'] and not any(v>=.5 for v,_ in possible):
                if localization(dict(row,boxes=[item['box']]))['ignored']:
                    continue
            found=[]
            for seen,th in zip(used,thresholds,strict=True):
                match=next((j for v,j in possible if v>=th and j not in seen),None)
                found.append(match is not None)
                if match is not None:
                    seen.add(match)
            flags.append(found)
            confidence.append(item['confidence'])
            labels.append(c)
    seen_classes=sorted(set(truth_labels))
    if not labels:
        return [dict(class_id=c,precision=0.,recall=0.,mAP50=0.,mAP50_95=0.,support=truth_labels.count(c)) for c in seen_classes]
    _,_,precision,recall,_,ap,classes,*_=ap_per_class(np.asarray(flags),np.asarray(confidence),
                                                     np.asarray(labels),np.asarray(truth_labels))
    return [dict(class_id=int(c),precision=float(p),recall=float(r),mAP50=float(a[0]),mAP50_95=float(a.mean()),
                 support=truth_labels.count(c)) for c,p,r,a in zip(classes,precision,recall,ap,strict=True)]

def pos_metrics(rows,pred,ids,prices,conf):
    detail, counts, confusion=[],[],Counter()
    for row in rows:
        # Common scope still records excluded/new-class boxes as localisation evidence and
        # penalises a common-class prediction wrongly assigned to a different target.
        items=[p for p in pred[row['id']]['items'] if p['confidence']>=conf]
        geo=localization(dict(row,boxes=[p['box'] for p in items]))
        truth=row['truth']
        expected=Counter(t['class_id'] for t in truth if t['class_id'] in ids)
        actual=Counter(p['class_id'] for i,p in enumerate(items) if i not in geo['ignored'] and p['class_id'] in ids)
        scope=ids if row['scope']=='full_visible_tray' else set(expected)
        correct=0
        for i,j in geo['matches'].items():
            t,p=truth[j]['class_id'],items[i]['class_id']
            if t in ids or p in ids:
                confusion[t,p]+=1
            correct+=int(t in ids and p==t)
        for j in geo['missed']:
            if truth[j]['class_id'] in ids:
                confusion[truth[j]['class_id'],-2]+=1
        for i in geo['false_positive']:
            if items[i]['class_id'] in ids:
                confusion[-2,items[i]['class_id']]+=1
        count_error=sum(abs(actual[c]-expected[c]) for c in scope)
        full=row['scope']=='full_visible_tray'
        detail.append(dict(id=row['id'],scenario=row.get('scenario'),annotation_scope=row['scope'],targets=sum(expected.values()),correct=correct,
            missed=sum(truth[j]['class_id'] in ids for j in geo['missed']),
            false_positive=sum(items[i]['class_id'] in ids for i in geo['false_positive']),
            merges=sum(items[i]['class_id'] in ids for i in geo['merged']),
            duplicates=sum(items[i]['class_id'] in ids for i in geo['duplicates']),
            out_of_catalog_as_supported=sum(truth[j]['class_id'] not in IDS and items[i]['class_id'] in ids
                                           for i,j in geo['matches'].items()),
            count_error=count_error,
            checkout_abs_error=abs(sum((actual[c]-expected[c])*prices[c] for c in scope)) if full else None,
            exact=(count_error==0) if full else None,
            seconds=pred[row['id']]['seconds']))
        for c in sorted(scope):
            if expected[c] or actual[c]:
                counts.append(dict(id=row['id'],class_id=c,expected=expected[c],predicted=actual[c],
                                   exact=expected[c]==actual[c]))
    total={k:sum(r[k] for r in detail) for k in ('targets','correct','missed','false_positive','merges','duplicates',
                                                'out_of_catalog_as_supported','count_error')}
    full=[r for r in detail if r['exact'] is not None]
    amount=[r['checkout_abs_error'] for r in full]
    present=[r for r in counts if r['expected']]
    repeated=[r for r in present if r['expected']>1]
    total.update(trays=len(rows),full_trays=len(full),exact=sum(r['exact'] for r in full),
                 positive_counts=len(present),positive_exact=sum(r['exact'] for r in present),
                 repeated_counts=len(repeated),repeated_exact=sum(r['exact'] for r in repeated),
                 checkout_mae=sum(amount)/len(amount) if amount else None,
                 cpu_p50_ms=1000*median(r['seconds'] for r in detail))
    return total,detail,counts,[dict(true_class=t,predicted_class=p,count=n) for (t,p),n in sorted(confusion.items())]

def write_csv(path,rows):
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('w',newline='',encoding='utf-8-sig') as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def summarize():
    ds=scenes()
    model_comparison,details,quantities,confusions,per_class=[],[],[],[],[]
    mapping=read(OUT/'data_audit.json')['operating_class_mapping']
    db=(ROOT/'backend/storage/bakery.sqlite3').as_uri()+'?mode=ro&immutable=1'
    with sqlite3.connect(db,uri=True) as conn:
        registry={row[1]:row for row in conn.execute('SELECT id,class_id,name,price FROM products')}
    for row in mapping:
        product_id,_,name,price=registry[row['catalog_class_id']]
        assert (name,price)==(row['product'],row['price']),row
        row['product_id']=product_id
    write_csv(OUT/'class_mapping.csv',mapping)
    prices={r['catalog_class_id']:r['price'] for r in mapping}
    for path in sorted((OUT/'predictions').glob('*.json')):
        result=read(path)
        pred=result['predictions']
        for subset,groups in [('single_test',('single_test',)),('single_valid',('single_valid',)),
                              ('tray_validation',('tray_validation',)),('real_tray_test',('old_test','new_test')),
                              ('synthetic_stress',('synthetic_test',))]:
            rows=[r for r in ds if r['group'] in groups and r['id'] in pred]
            if not rows:
                continue
            for scope,ids in [('common8',IDS[:8]),('operating14',IDS)]:
                prefix=dict(model=result['model'],size=result['size'],subset=subset,scope=scope)
                ap=detection_metrics(rows,pred,ids)
                detector,per_tray,counts,confusion=pos_metrics(rows,pred,ids,prices,.25)
                d={k:(sum(r[k] for r in ap)/len(ap) if ap else None) for k in ('precision','recall','mAP50','mAP50_95')}
                model_comparison.append(dict(prefix,**detector,**d,classes_with_labels=len(ap),
                    peak_rss_mib=result['peak_rss_mib'],replay_fps=result['replay']['fps'] if result['replay'] else None))
                per_class.extend(dict(prefix,**r) for r in ap)
                details.extend(dict(prefix,**r) for r in per_tray)
                quantities.extend(dict(prefix,**r) for r in counts)
                confusions.extend(dict(prefix,**r) for r in confusion)
    for fn,rows in [('comparison',model_comparison),('per_class',per_class),('scene_details',details),
                    ('quantities',quantities),('confusion_matrix',confusions)]:
        write_csv(OUT/f'{fn}.csv',rows)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model')
    cli.add_argument('--sizes',nargs='+',type=int,default=[416])
    cli.add_argument('--groups',nargs='+',default=['single_test','single_valid','tray_validation','old_test','new_test','synthetic_test'])
    args=cli.parse_args()
    if args.model=='summary':
        summarize()
    elif args.model=='dino':
        saved_dino()
    else:
        run_yolo(args.model,args.sizes,args.groups)
if __name__=='__main__':
    main()


