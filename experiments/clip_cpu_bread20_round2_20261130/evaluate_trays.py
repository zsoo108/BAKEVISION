"""Score tray variants using round-one IoU and ignore-region rules."""
import csv
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='3'

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
BASE = OUT.with_name('clip_cpu_bread20_20261130')
sys.path.insert(0,str(BASE))
from features import ROOT, read, save
from tray_compare import localization


def main():
    with (ROOT/'products.csv').open(encoding='utf-8-sig',newline='') as f:
        catalog = {int(r['class_id']):(r['name'],int(r['price'])) for r in csv.DictReader(
            line for line in f if line.strip())}
    selected = read(OUT/'classification.json')['selected_on_validation']
    logistic = joblib.load(OUT/f'{selected}.joblib')
    previous = joblib.load(BASE/'classifiers/logistic_regression.joblib')
    text = np.load(BASE/'embeddings.npz',allow_pickle=False)['clip_text']
    aggregates = defaultdict(list)
    support = []

    for baseline in read(BASE/'tray_detections.json'):
        row = read(OUT/(baseline['id']+'.json'))
        expected = Counter(t['class_id'] for t in row['truth'])
        complete = not row['ignore']
        smaller = OUT/('smaller_'+baseline['id']+'.json')
        if smaller.is_file():
            reduced = read(smaller)
            assert reduced['sha256']==row['sha256']
            for run in reduced['runs']:
                run['decode_seconds'] = reduced['decode_seconds']
                row['runs'].append(run)
        for run in row['runs']:
            settings = (run['prompt'],run['box_threshold'],run['text_threshold'],run['nms_iou'])
            if settings == ('baseline',.20,.20,.40):
                assert np.allclose(run['boxes'],baseline['boxes'],atol=.01)
            X = np.asarray(run['X'],dtype=np.float32).reshape(-1,512)
            backgrounds = np.asarray(run['background'],dtype=np.float32).reshape(len(X),8)
            tray = {**row,'boxes':run['boxes']}
            with threadpool_limits(limits=3):
                for method in ('zero_shot','round1_logistic','round2_logistic','round2_hybrid',
                               'round2_hybrid_background','round2_hybrid_review','round2_hybrid_review_lenient',
                               'round2_hybrid_both'):
                    start = time.perf_counter()
                    scores = X@text.T
                    zero = scores.argmax(axis=1)
                    zero_margin = np.diff(np.sort(scores,axis=1)[:,-2:],axis=1).ravel()
                    remove = np.zeros(len(X),dtype=bool)
                    review = np.zeros(len(X),dtype=bool)
                    prediction = zero
                    if method == 'round1_logistic' and len(X):
                        prediction = previous.predict(X)
                    if method.startswith('round2') and len(X):
                        if method == 'round2_logistic':
                            prediction = logistic.predict(X)
                        else:
                            probabilities = logistic.predict_proba(X)
                            top = probabilities.argmax(axis=1)
                            use_lr = np.isin(zero,logistic.classes_)
                            prediction = np.where(use_lr,logistic.classes_[top],zero)
                            if method.endswith(('review','both')):
                                review = np.where(use_lr,probabilities.max(axis=1)<.50,zero_margin<.02)
                            if method.endswith('review_lenient'):
                                review = np.where(use_lr,probabilities.max(axis=1)<.25,zero_margin<.008)
                            if method.endswith(('background','both')):
                                remove = backgrounds.max(axis=1)>scores.max(axis=1)+.01
                    classification_seconds = time.perf_counter()-start
                    kept = np.flatnonzero(~remove)
                    filtered = {**tray,'boxes':[tray['boxes'][i] for i in kept]}
                    geometry = localization(filtered)
                    matched = geometry['matches']
                    truth = row['truth']
                    correct = sum(int(prediction[kept[i]])==truth[j]['class_id'] for i,j in matched.items())
                    confirmed = sum(int(prediction[kept[i]])==truth[j]['class_id'] and not review[kept[i]]
                                    for i,j in matched.items())
                    flags = [i for i in range(len(kept)) if review[kept[i]] and i not in geometry['ignored']]
                    flagged_correct = sum(i in matched and int(prediction[kept[i]])==truth[matched[i]]['class_id']
                                          for i in flags)
                    counts = Counter(int(prediction[i]) for k,i in enumerate(kept)
                                     if k not in geometry['ignored'] and not review[i])
                    scope = sorted(catalog if complete else expected)
                    absolute_count_error = sum(abs(counts[cid]-expected[cid]) for cid in scope)
                    expected_won = sum(expected[cid]*catalog[cid][1] for cid in scope)
                    actual_won = sum(counts[cid]*catalog[cid][1] for cid in scope)
                    name = (*settings,method)
                    decode_seconds = run.get('decode_seconds',row['decode_seconds'])
                    duration = decode_seconds+run['dino_seconds']+run['clip_seconds']+classification_seconds
                    aggregate = dict(tray=row['id'],complete=complete,truth=len(truth),boxes=len(kept),
                        matched=len(matched),correct=correct,confirmed_correct=confirmed,
                        missed=len(geometry['missed']),false_positive=len(geometry['false_positive']),
                        ignored=len(geometry['ignored']),duplicates=len(geometry['duplicates']),merged=len(geometry['merged']),
                        background_rejected=int(remove.sum()),review=len(flags),correct_flagged=flagged_correct,
                        count_error=absolute_count_error,exact=absolute_count_error==0 and not flags,
                        exact_localization_and_sku=confirmed==len(truth) and not geometry['false_positive'],
                        expected_won=expected_won,predicted_won=actual_won,won_error=actual_won-expected_won,
                        decode_seconds=decode_seconds,dino_seconds=run['dino_seconds'],
                        clip_seconds=run['clip_seconds'],classify_seconds=classification_seconds,total_seconds=duration)
                    aggregates[name].append(aggregate)
                    for cid in scope:
                        support.append(dict(prompt=settings[0],box_threshold=settings[1],text_threshold=settings[2],
                            nms_iou=settings[3],method=method,tray=row['id'],class_id=cid,product=catalog[cid][0],
                            expected=expected[cid],predicted=counts[cid],absolute_error=abs(counts[cid]-expected[cid])))
    summary,details = [],[]
    for (prompt,box,text_threshold,nms,method), rows in aggregates.items():
        base = dict(prompt=prompt,box_threshold=box,text_threshold=text_threshold,nms_iou=nms,method=method)
        details.extend({**base,**row} for row in rows)
        keys = ('truth','boxes','matched','correct','confirmed_correct','missed','false_positive','ignored','duplicates',
                'merged','background_rejected','review','correct_flagged','count_error')
        total = {key:sum(row[key] for row in rows) for key in keys}
        complete = [row for row in rows if row['complete']]
        def median(key):
            return float(np.median([row[key] for row in rows]))
        summary.append(dict(**base,**total,complete_trays=len(complete),exact_trays=sum(row['exact'] for row in complete),
            exact_localization_and_sku_trays=sum(row['exact_localization_and_sku'] for row in complete),
            missed_rate=total['missed']/total['truth'],
            false_positive_rate=total['false_positive']/max(1,total['boxes']-total['ignored']),
            complete_tray_won_mae=sum(abs(row['won_error']) for row in complete)/len(complete),
            complete_tray_won_signed=sum(row['won_error'] for row in complete),
            p50_dino_seconds=median('dino_seconds'),p50_clip_seconds=median('clip_seconds'),
            p50_total_seconds=median('total_seconds'),max_total_seconds=max(row['total_seconds'] for row in rows)))

    for name, rows in [('tray_summary.csv',summary),('tray_detail.csv',details),('tray_quantity_by_product.csv',support)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save(OUT/'tray_summary.json',summary)


if __name__=='__main__':
    main()
