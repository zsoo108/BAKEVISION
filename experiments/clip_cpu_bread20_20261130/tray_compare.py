"""Assess fixed DINO boxes, classification, and counts separately on real trays."""
from collections import Counter
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from compare import write_csv
from features import OUT, read, save


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def intersection(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])


def iou(a,b):
    shared=intersection(a,b)
    return shared/max(1e-9,area(a)+area(b)-shared)


def localization(row):
    boxes,truth=row['boxes'],row['truth']
    merged=[i for i,b in enumerate(boxes)
            if sum(intersection(b,t['box'])>=.5*area(t['box']) for t in truth)>=2]
    ranked=sorted((iou(b,t['box']),i,j) for i,b in enumerate(boxes) if i not in merged
                  for j,t in enumerate(truth) if iou(b,t['box'])>=.5)
    matched={}
    for _,i,j in reversed(ranked):
        if i not in matched and j not in matched.values():
            matched[i]=j
    remaining=[i for i in range(len(boxes)) if i not in matched and i not in merged]
    ignored=[i for i in remaining if any(
        intersection(boxes[i],target)>=.5*area(boxes[i]) for target in row['ignore'])]
    duplicates=[i for i in remaining if i not in ignored and any(
        iou(boxes[i],truth[j]['box'])>=.5 for j in matched.values())]
    return dict(matches=matched,merged=merged,ignored=ignored,duplicates=duplicates,
        missed=[j for j in range(len(truth)) if j not in matched.values()],
        false_positive=[i for i in range(len(boxes)) if i not in matched and i not in ignored])


def main():
    metrics=read(OUT/'classification_metrics.json')
    name=metrics['selected_on_validation']
    labels=np.array(metrics['labels'])
    estimator=joblib.load(OUT/'classifiers'/f'{name}.joblib')
    archive=np.load(OUT/'tray_embeddings.npz',allow_pickle=False)
    X,text=archive['X'],archive['clip_text']
    trays=read(OUT/'tray_detections.json')
    results=[]
    table=[]
    for row in trays:
        start=row['feature_start']
        x=X[start:start+len(row['boxes'])]
        geometry=localization(row)
        truth=row['truth']
        with threadpool_limits(limits=4):
            zt=time.perf_counter()
            zero=(x@text.T).argmax(axis=1)
            zs=time.perf_counter()-zt
            st=time.perf_counter()
            learned=estimator.predict(x) if len(x) else np.empty(0,dtype=np.int64)
            ls=time.perf_counter()-st
        hybrid=np.where(np.isin(zero,labels),learned,zero)
        expected=Counter(t['class_id'] for t in truth)
        outputs={}
        for method,pred,elapsed in [('zero_shot_20',zero,zs),(name,learned,ls),(f'{name}_with_zero_shot_fallback',hybrid,zs+ls)]:
            correct=sum(pred[i]==truth[j]['class_id'] for i,j in geometry['matches'].items())
            counts=Counter(int(label) for i,label in enumerate(pred) if i not in geometry['ignored'])
            # The public picture labels only croissants; other counts are recorded but not scored.
            scope=expected.keys() if row['ignore'] else expected.keys() | counts.keys()
            error=sum(abs(counts.get(i,0)-expected.get(i,0)) for i in scope)
            output=dict(predicted_class_ids=pred.tolist(),correct_location_and_class=int(correct),
                class_accuracy_on_matched_boxes=correct/len(geometry['matches']) if geometry['matches'] else None,
                counts=dict(counts),absolute_count_error=error,classifier_seconds=elapsed,
                total_cpu_seconds=row['dino_seconds']+row['clip_seconds']+elapsed)
            outputs[method]=output
            table.append((row['id'],method,len(truth),len(row['boxes']),len(geometry['matches']),int(correct),
                len(geometry['merged']),len(geometry['duplicates']),len(geometry['missed']),
                len(geometry['false_positive']),error,row['dino_seconds'],row['clip_seconds'],elapsed))
        results.append(dict(id=row['id'],truth_counts=dict(expected),geometry=geometry,methods=outputs))
    write_csv('tray_comparison.csv',table,['tray','method','truth_objects','boxes','matched_boxes','matched_sku',
        'merged','duplicates','missed','false_positive_boxes','absolute_count_error','dino_seconds','clip_seconds','classifier_seconds'])
    save(OUT/'tray_evaluation.json',results)


if __name__ == '__main__':
    main()
