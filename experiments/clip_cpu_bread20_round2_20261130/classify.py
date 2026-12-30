"""Compare zero shot and weighted/unweighted logistic regression on both test sets."""
import csv
import os
import sys
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '3'

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
BASE = OUT.with_name('clip_cpu_bread20_20261130')
sys.path.insert(0, str(BASE))
from compare import evaluate, latency
from features import ROOT, save


def write_csv(name, fields, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    bundle = np.load(OUT/'embeddings.npz',allow_pickle=False)
    X,y,split,text = (bundle[k] for k in ('X','y','split','clip_text'))
    tr = split=='train'
    tests = {'validation':split=='valid','round1_test':(split=='test')&(np.arange(len(y))<1720),
             'expanded_test':split=='test','new_photos_test':(split=='test')&(np.arange(len(y))>=1720)}
    ids = list(range(len(text)))
    names = {}
    with (ROOT/'products.csv').open(encoding='utf-8-sig',newline='') as file:
        for row in csv.DictReader(line for line in file if line.strip()):
            names[int(row['class_id'])] = row['name']
    baseline = joblib.load(BASE/'classifiers/logistic_regression.joblib')
    methods = {'zero_shot_20':(lambda x:(x@text.T).argmax(axis=1),None,ids),
               'round1_logistic':(baseline.predict,None,baseline.classes_)}
    trained = sorted(set(y[tr]))
    results, per_class = {}, []
    with threadpool_limits(limits=3):
        for method, weight in [('logistic_unweighted',None),('logistic_balanced','balanced')]:
            model = LogisticRegression(C=10,max_iter=500,random_state=42,class_weight=weight)
            now = time.perf_counter()
            model.fit(X[tr],y[tr])
            elapsed = time.perf_counter()-now
            joblib.dump(model,OUT/f'{method}.joblib',compress=3)
            methods[method] = (model.predict,elapsed,model.classes_)

        for name,(predict,elapsed,model_ids) in methods.items():
            info = {'fit_seconds':elapsed,'latency':latency(predict,X[tests['expanded_test']])}
            for scope,test in tests.items():
                if not np.any(test):
                    continue
                pred = predict(X[test])
                metrics = evaluate(y[test],pred,sorted(set(y[test])))
                info[scope] = {key:val for key,val in metrics.items() if key!='per_class'}
                by_class = {r['id']:r for r in metrics['per_class']}
                for cid in ids:
                    record = by_class.get(cid,dict(support=0,precision=None,recall=None,f1=None))
                    per_class.append(dict(model=name,scope=scope,class_id=cid,product=names[cid],
                        trained=int(cid in model_ids) if name!='zero_shot_20' else '',
                        support=record['support'],precision=record['precision'],recall=record['recall'],f1=record['f1']))
                if scope=='expanded_test':
                    matrix=confusion_matrix(y[test],pred,labels=ids)
                    write_csv(f'confusion_{name}.csv',['actual',*map(str,ids)],
                              [dict(actual=i,**dict(zip(map(str,ids),row))) for i,row in enumerate(matrix)])
            results[name] = info

    selected = max((key for key in methods if key.startswith('logistic')),
                   key=lambda key:results[key]['validation']['f1_macro'])
    save(OUT/'classification.json',dict(methods=results,selected_on_validation=selected,
        class_count=len(text),trained=[int(i) for i in trained],
        split_support={name:{int(i):int(np.sum((y==i)&(split==name))) for i in ids}
                       for name in ('train','valid','test')}))
    write_csv('classification_by_product.csv',
              ['model','scope','class_id','product','trained','support','precision','recall','f1'],per_class)
    print(selected,{name:round(r['expanded_test']['f1_macro'],3) for name,r in results.items()},flush=True)


if __name__ == '__main__':
    main()
