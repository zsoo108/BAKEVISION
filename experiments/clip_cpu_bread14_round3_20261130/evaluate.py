"""Select on validation trays, then compare frozen settings on both test suites."""
import argparse
import itertools
import time
from collections import Counter, defaultdict
from statistics import median

from common import EXCLUDED, IDS, OUT, R2, UNKNOWN, read, save
from classify import FITTED, classification, models, products, write_csv
from detect import geometries, key
from tray_compare import localization
import numpy as np

BASE=('baseline',.20,.40,.20)
PREVIOUS=('round2_600',.25,.40,.20)


def screen(method, X, text, estimators, excluded_gap, probability_floor):
    pred,confidence=classification(method,X,text,estimators)
    dots=X@text.T
    gap=dots[:,list(EXCLUDED)].max(axis=1)-dots[:,list(IDS)].max(axis=1)
    return np.where((gap>excluded_gap)|(confidence<probability_floor),UNKNOWN,pred),dots


def score(row, run, method, text, estimators, catalog, guard=None, background=None):
    begin=time.perf_counter()
    X=np.asarray(run['X'],dtype=np.float32).reshape(-1,512)
    if guard is None:
        pred,_=classification(method,X,text,estimators)
    else:
        pred,_=screen(method,X,text,estimators,*guard)
    keep=np.ones(len(X),dtype=bool)
    if background is not None and len(X):
        scores=X@text.T
        bg=np.asarray(run['background'],dtype=np.float32)
        keep=bg.max(axis=1) <= scores.max(axis=1)+background
    classify_seconds=time.perf_counter()-begin
    boxes=[b for b,k in zip(run['boxes'],keep,strict=True) if k]
    pred=pred[keep]
    geo=localization({**row,'boxes':boxes})
    truth=[obj['class_id'] for obj in row['truth']]
    accepted=Counter(int(label) for index,label in enumerate(pred)
                     if label!=UNKNOWN and index not in geo['ignored'])
    scopes=set(IDS) if row['scope']=='full_visible_tray' else set(truth)&set(IDS)
    expected=Counter(truth)
    hits=sum(truth[j] in IDS and truth[j]==pred[i] for i,j in geo['matches'].items())
    unknown=sum(truth[j] in EXCLUDED and pred[i]==UNKNOWN for i,j in geo['matches'].items())
    unsupported_as_supported=sum(truth[j] in EXCLUDED and pred[i] in IDS for i,j in geo['matches'].items())
    unsupported_as_catalog=sum(truth[j] in EXCLUDED and pred[i] in EXCLUDED for i,j in geo['matches'].items())
    known_rejected=sum(truth[j] in IDS and pred[i]==UNKNOWN for i,j in geo['matches'].items())
    outside=lambda p: not bool(set(p)&set(EXCLUDED))
    count_error=sum(abs(accepted[c]-expected[c]) for c in scopes)
    checkout_supported=sum((accepted[i]-expected[i])*catalog[i][1] for i in scopes)
    full=row['scope']=='full_visible_tray'
    full_error=sum((accepted[i]-expected[i])*catalog[i][1] for i in catalog) if full else None
    unknown_total=sum(label==UNKNOWN and i not in geo['ignored'] for i,label in enumerate(pred))
    exact_known=full and count_error==0 and (not outside(truth) or unknown_total==0)
    exact_all=full and accepted==expected and unknown_total==0
    return dict(tray=row['id'],suite=row['group'],scope=row['scope'],truth14=sum(i in IDS for i in truth),
       truth_unsupported=sum(i in EXCLUDED for i in truth),correct14=int(hits),unsupported_unknown=int(unknown),
       unsupported_as_supported=int(unsupported_as_supported),unsupported_as_excluded=int(unsupported_as_catalog),
       supported_rejected=int(known_rejected),unknown_predictions=int(unknown_total),
       missed14=sum(truth[j] in IDS for j in geo['missed']),
       missed_unsupported=sum(truth[j] in EXCLUDED for j in geo['missed']),
       false_positive=len(geo['false_positive']),merged=len(geo['merged']),duplicates=len(geo['duplicates']),
       ignored=len(geo['ignored']),removed_background=int((~keep).sum()),count_error=count_error,
       exact_known=exact_known,exact_all=exact_all,known_won_abs_error=abs(checkout_supported),
       full_won_abs_error=abs(full_error) if full else None,
       dino_seconds=run['dino_seconds'],clip_seconds=run['clip_seconds'],
       total_seconds=run['decode_seconds']+run['dino_seconds']+run['clip_seconds']+classify_seconds,
       quantities=[dict(class_id=i,expected=expected[i],predicted=accepted[i],error=accepted[i]-expected[i])
                   for i in sorted(scopes)])


def load(stage):
    return [read(file) for file in sorted((OUT/f'detection_{stage}').glob('*.json'))]


def select(text, estimators, catalog):
    from common import validation_scenes
    plan=OUT/'frozen_validation_plan.json'
    if plan.exists():
        print('Using existing frozen validation plan',read(plan),flush=True)
        return
    val=load('validation')
    assert {r['id'] for r in val}=={r['id'] for r in validation_scenes()}
    older=np.load(R2/'embeddings.npz',allow_pickle=False)
    negatives=(older['split']=='valid') & np.isin(older['y'],EXCLUDED)
    negatives_X=older['X'][negatives]
    assert len(negatives_X)>0
    candidates=[]
    for geometry,method,delta,floor,bg in itertools.product(
            geometries(),FITTED,(0.,.025),(.0,.45),(None,.015)):
        guard=(delta,floor)
        rows=[score(row,row['runs'][key(geometry)],method,text,estimators,catalog,guard,bg) for row in val]
        neg,_=screen(method,negatives_X,text,estimators,*guard)
        r=dict(geometry=list(geometry),method=method,excluded_gap=delta,probability_floor=floor,
            background_margin=bg,correct14=sum(row['correct14'] for row in rows),truth14=sum(row['truth14'] for row in rows),
            count_error=sum(row['count_error'] for row in rows),missed14=sum(row['missed14'] for row in rows),
            false_positive=sum(row['false_positive'] for row in rows),duplicates=sum(row['duplicates'] for row in rows),
            merged=sum(row['merged'] for row in rows),valid_excluded_count=len(neg),
            valid_excluded_rejected=int((neg==UNKNOWN).sum()),mean_seconds=sum(x['total_seconds'] for x in rows)/len(rows))
        candidates.append(r)
    # Give repeated unsupported errors weight only after supported localization and classification.
    chosen=max(candidates,key=lambda r:(r['correct14'],r['valid_excluded_rejected'],-r['count_error'],
           -r['false_positive'],-r['missed14'],-r['merged']-r['duplicates'],-r['mean_seconds']))
    save(plan,chosen)
    write_csv('validation_search.csv',candidates)
    print('Frozen',chosen,flush=True)


def test(text, estimators, catalog):
    from common import test_scenes
    tests=load('test')
    assert {r['id'] for r in tests}=={r['id'] for r in test_scenes()}
    plan=read(OUT/'frozen_validation_plan.json')
    selected=tuple(plan['geometry'])
    rule=(plan['excluded_gap'],plan['probability_floor'])
    methods=[
       ('BAKEVISION_baseline20',BASE,'zero20',None,None),
       ('Round2_18',PREVIOUS,'previous18',None,None),
       ('Round3_14_with_unknown',selected,plan['method'],rule,plan['background_margin']),
    ]
    methods.extend(('Fixed_'+name,selected,name,None,None)
                   for name in ('zero20','zero14',*FITTED,'previous18'))
    rows=[]
    counts=[]
    for row in tests:
        for name,config,method,guard,bg in methods:
            aggregate=score(row,row['runs'][key(config)],method,text,estimators,catalog,guard,bg)
            counts.extend(dict(tray=row['id'],suite=row['group'],model=name,product=catalog[p['class_id']][0],**p)
                          for p in aggregate.pop('quantities'))
            rows.append(dict(model=name,**aggregate))
    write_csv('tray_detail.csv',rows)
    write_csv('tray_quantities.csv',counts)
    metrics=[]
    for name,*_ in methods:
        for suite in ('old_test','new_test','combined'):
            subset=[r for r in rows if r['model']==name and (r['suite']==suite or suite=='combined')]
            total_keys=('truth14','correct14','truth_unsupported','unsupported_unknown','unsupported_as_supported',
                        'unsupported_as_excluded','supported_rejected','unknown_predictions','missed14','missed_unsupported',
                        'false_positive','merged','duplicates','ignored','removed_background','count_error')
            total={k:sum(r[k] for r in subset) for k in total_keys}
            full=[r for r in subset if r['full_won_abs_error'] is not None]
            metrics.append(dict(model=name,suite=suite,trays=len(subset),**total,
                joint_accuracy_14=total['correct14']/total['truth14'],
                full_trays=len(full),full_exact_14=sum(r['exact_known'] for r in full),
                full_exact_all=sum(r['exact_all'] for r in full),
                full_won_mae=(sum(r['full_won_abs_error'] for r in full)/len(full)) if full else None,
                full_known_won_mae=(sum(r['known_won_abs_error'] for r in full)/len(full)) if full else None,
                p50_cpu_seconds=median(r['total_seconds'] for r in subset),
                p50_dino_seconds=median(r['dino_seconds'] for r in subset),
                p50_clip_seconds=median(r['clip_seconds'] for r in subset)))
    write_csv('tray_comparison.csv',metrics)
    save(OUT/'tray_comparison.json',metrics)
    print('Test complete',len(tests),'scenes',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('select','test'))
    mode=parser.parse_args().stage
    text=np.load(OUT/'real_features.npz',allow_pickle=False)['clip_text']
    (select if mode=='select' else test)(text,models(),products())

if __name__=='__main__':
    main()
