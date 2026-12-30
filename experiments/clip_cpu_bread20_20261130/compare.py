"""Fit four lightweight classifiers and score them on identical frozen embeddings."""
import csv
import os
import time
import warnings

for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='4'

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from features import OUT, ROOT, read, save

warnings.filterwarnings('ignore',message='X does not have valid feature names.*')


def write_csv(name, rows, fields):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def evaluate(y, pred, labels):
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),precision_macro=p.mean(),recall_macro=r.mean(),f1_macro=f.mean(),
                per_class=[dict(id=int(i),precision=float(a),recall=float(b),f1=float(c),support=int(n))
                           for i,a,b,c,n in zip(labels,p,r,f,s,strict=True)])


def latency(predict, examples):
    predict(examples[:16])
    times=[]
    for item in examples[:100]:
        start=time.perf_counter_ns()
        predict(item[None,:])
        times.append((time.perf_counter_ns()-start)/1e6)
    return dict(ms_p50=float(np.median(times)),ms_p95=float(np.percentile(times,95)),n=len(times))


def main():
    features=np.load(OUT/'embeddings.npz',allow_pickle=False)
    X,y,split,prototypes=(features[k] for k in ('X','y','split','clip_text'))
    tr,valid,test=(split==x for x in ('train','valid','test'))
    labels=sorted(set(y[tr]))
    assert set(y[valid])==set(y[test])==set(labels)
    all_ids=list(range(len(prototypes)))
    models={
        'logistic_regression':LogisticRegression(C=10,max_iter=400,random_state=42),
        'svm':SVC(C=10,gamma='scale',kernel='rbf',random_state=42),
        'lightgbm':LGBMClassifier(n_estimators=100,num_leaves=15,min_child_samples=2,
                                   learning_rate=.07,n_jobs=4,random_state=42,verbosity=-1),
        'mlp':MLPClassifier(hidden_layer_sizes=(96,),alpha=.001,max_iter=150,random_state=42),
    }
    weights=compute_sample_weight('balanced',y[tr])
    methods={
        'clip_zero_shot_20':(lambda x:(x@prototypes.T).argmax(axis=1)),
        'clip_zero_shot_shared':(lambda x:np.array(labels)[(x@prototypes[labels].T).argmax(axis=1)]),
    }
    timings={}
    bundle=OUT/'classifiers'
    bundle.mkdir(exist_ok=True)
    with threadpool_limits(limits=4):
        for name,model in models.items():
            start=time.perf_counter()
            model.fit(X[tr],y[tr],sample_weight=weights)
            timings[name]=time.perf_counter()-start
            joblib.dump(model,bundle/f'{name}.joblib',compress=3)
            methods[name]=model.predict
            print(f'{name}: fit {timings[name]:.2f} s',flush=True)
        result={}
        details=[]
        names={r['class_id']:r['display_name'] for r in read(ROOT/'data/bread20_preparation/classes.json')['classes']}
        for name,predict in methods.items():
            test_pred=predict(X[test])
            result[name]=dict(validation=evaluate(y[valid],predict(X[valid]),labels),
                test=evaluate(y[test],test_pred,labels),fit_seconds=timings.get(name),
                classifier_latency=latency(predict,X[test]))
            matrix=confusion_matrix(y[test],test_pred,labels=all_ids)
            write_csv(f'confusion_{name}.csv',[(f'{i} {names[i]}',*row) for i,row in enumerate(matrix)],
                      ['actual / predicted',*(f'{i} {names[i]}' for i in all_ids)])
            details.extend((name,i,names[i],r['support'],r['recall'],r['precision'],r['f1'])
                           for r in result[name]['test']['per_class'] for i in [r['id']])
            details.extend((name,i,names[i],0,'','','') for i in all_ids if i not in labels)
        selected=max(models,key=lambda name:result[name]['validation']['f1_macro'])
        write_csv('model_comparison.csv',[(name,r['validation']['f1_macro'],
            *(r['test'][k] for k in ('accuracy','precision_macro','recall_macro','f1_macro')),
            r['classifier_latency']['ms_p50'],r['classifier_latency']['ms_p95'],r['fit_seconds'])
            for name,r in result.items()],['model','validation_macro_f1','test_accuracy','test_macro_precision',
                        'test_macro_recall','test_macro_f1','classifier_ms_p50','classifier_ms_p95','fit_seconds'])
        write_csv('per_product.csv',details,['model','class_id','product','test_support','class_accuracy_recall','precision','f1'])
        save(OUT/'classification_metrics.json',dict(selected_on_validation=selected,labels=[int(x) for x in labels],
            split_sizes=dict(train=int(tr.sum()),valid=int(valid.sum()),test=int(test.sum())),methods=result))
        print(f'Validation selected {selected}',flush=True)


if __name__=='__main__':
    main()
