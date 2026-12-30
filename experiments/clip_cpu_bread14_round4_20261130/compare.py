"""Freeze a lower-cost basket policy on validation, and score existing real test trays."""
import argparse
import csv
from statistics import median
from measure import CONFIGS, OUT, R3, key, read, save, test_scenes, validation_scenes
from evaluate import score, models
from classify import products
import numpy as np

BASE=('individual',.25,.40,.20)
CLASSIFIER='augmented14'

def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def combine(rows):
    fields=('truth14','correct14','truth_unsupported','unsupported_unknown','unsupported_as_supported',
            'unsupported_as_excluded','missed14','missed_unsupported','supported_rejected','false_positive',
            'merged','duplicates','count_error','removed_background')
    full=[r for r in rows if r['scope']=='full_visible_tray']
    return {**{k:sum(int(r[k]) for r in rows) for k in fields},'trays':len(rows),'full_trays':len(full),
            'exact14':sum(int(r['exact_known']) for r in full),
            'full_won_mae':sum(r['full_won_abs_error'] for r in full)/len(full),
            'known_won_mae':sum(r['known_won_abs_error'] for r in full)/len(full),
            'p50_cpu_seconds':float(median(r['total_seconds'] for r in rows))}

def check(row, edge, geometry, stage):
    if stage=='validation' and edge==600:
        return read(R3/'detection_validation'/(row['id']+'.json'))['runs'][key(geometry)]
    return read(OUT/stage/(row['id']+'.json'))[f'{edge}/{key(geometry)}']

def select(text, weights, catalog):
    p=OUT/'selection.json'
    if p.exists():
        print(read(p))
        return
    scenes=validation_scenes()
    candidates=[]
    for edge in (600,480,384):
        for geometry in ([BASE,('individual',.22,.40,.20)] if edge==600 else CONFIGS):
            for margin in (None,.015):
                rows=[score(row,check(row,edge,geometry,'validation'),CLASSIFIER,text,weights,catalog,
                            guard=(0.,0.),background=margin) for row in scenes]
                candidates.append(dict(edge=edge,geometry=list(geometry),background=margin,**combine(rows)))
    # Prefer correct units, then fewer deviations and extra detections. Break ties by the
    # smaller input and then a higher detection threshold, independent of runtime jitter.
    chosen=max(candidates,key=lambda row:(row['correct14'],-row['count_error'],-row['false_positive'],
                 -row['missed14'],-row['edge'],row['geometry'][1],row['background'] is None))
    save(p,chosen)
    write_csv('validation.csv',candidates)
    print('Selected',chosen,flush=True)

def test(text, weights, catalog):
    plan=read(OUT/'selection.json')
    rows=[]
    counts=[]
    for row in test_scenes():
        for method,edge,geometry,classifier,guard,margin in (
          ('round2_18',600,BASE,'previous18',None,None),
          ('round4_14_baseline_detector',600,BASE,CLASSIFIER,(0.,0.),None),
          ('round4_14_validation_selected',plan['edge'],tuple(plan['geometry']),CLASSIFIER,(0.,0.),plan['background'])):
            detail=score(row,check(row,edge,geometry,'test'),classifier,text,weights,catalog,guard,margin)
            for q in detail.pop('quantities'):
                counts.append(dict(model=method,tray=row['id'],product=catalog[q['class_id']][0],**q))
            rows.append(dict(model=method,**detail))
    write_csv('tray_details.csv',rows)
    write_csv('product_quantities.csv',counts)
    metrics=[]
    for model in dict.fromkeys(r['model'] for r in rows):
        for suite in ('old_test','new_test','combined'):
            selected=[r for r in rows if r['model']==model and (suite=='combined' or r['suite']==suite)]
            group_counts=[r for r in counts if r['model']==model and any(r['tray']==q['tray'] for q in selected) and r['expected']>0]
            metrics.append(dict(model=model,suite=suite,**combine(selected),
                     positive_sku_counts=len(group_counts),
                     positive_sku_exact=sum(int(r['error']==0) for r in group_counts)))
    write_csv('comparison.csv',metrics)
    save(OUT/'comparison.json',metrics)
    print([r for r in metrics if r['suite']=='combined'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['select','test'])
    mode=parser.parse_args().stage
    text=np.load(R3/'real_features.npz',allow_pickle=False)['clip_text']
    (select if mode=='select' else test)(text,models(),products())
