"""Train lightweight CPU classifiers and evaluate identical sample splits."""
import csv
from collections import Counter

from common import IDS, OUT, R2, ROOT, read, save
from data_features import TECHNIQUES
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

FITTED=('lr14','balanced14','augmented14')

def write_csv(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as stream:
        output=csv.DictWriter(stream,fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)

def products():
    with (ROOT/'products.csv').open(encoding='utf-8-sig',newline='') as stream:
        return {int(r['class_id']):(r['name'],int(r['price'])) for r in csv.DictReader(l for l in stream if l.strip())}

def fit():
    real=np.load(OUT/'real_features.npz',allow_pickle=False)
    augmented=np.load(OUT/'augmented_features.npz',allow_pickle=False)
    X,y,split,text=(real[k] for k in ('X','y','split','clip_text'))
    train=split=='train'
    valid=split=='valid'
    test=split=='test'
    assert set(y[train])==set(y[valid])==set(y[test])==set(IDS)
    model_dir=OUT/'models'
    model_dir.mkdir(exist_ok=True)
    models={}
    def learn(name,weight,aug=None):
        model=LogisticRegression(C=10,max_iter=700,class_weight=weight,random_state=42)
        xx,yy=X[train],y[train]
        if aug is not None:
            xx=np.concatenate([xx,augmented['X'][aug]])
            yy=np.concatenate([yy,augmented['y'][aug]])
        models[name]=model.fit(xx,yy)
        joblib.dump(model,model_dir/(name+'.joblib'),compress=3)
    learn('lr14',None)
    learn('balanced14','balanced')
    learn('augmented14','balanced',np.ones(len(augmented['y']),dtype=bool))
    for technique in TECHNIQUES:
        learn('only_'+technique,'balanced',augmented['technique']==technique)
    models['previous18']=joblib.load(R2/'logistic_balanced.joblib')
    methods={name:model.predict for name,model in models.items()}
    methods['zero20']=lambda x:(x@text.T).argmax(axis=1)
    methods['zero14']=lambda x:np.array(IDS)[(x@text[list(IDS)].T).argmax(axis=1)]
    results={}
    detail=[]
    names=products()
    for method,predict in methods.items():
        sections={}
        for scope,mask in (('validation',valid),('test',test),('new_test',test&np.char.startswith(real['id'],'new:'))):
            actual,pred=y[mask],predict(X[mask])
            labels=sorted(set(actual))
            p,r,f,n=precision_recall_fscore_support(actual,pred,labels=labels,zero_division=0)
            sections[scope]={'accuracy':float(accuracy_score(actual,pred)),'macro_f1':float(f.mean()),
                             'samples':len(actual),'classes':len(labels)}
            for i,a,b,c,length in zip(labels,p,r,f,n,strict=True):
                detail.append(dict(model=method,scope=scope,class_id=i,product=names[i][0],
                                   precision=a,recall=b,f1=c,samples=length))
            if scope=='test':
                matrix=confusion_matrix(actual,pred,labels=list(range(20)))
                write_csv('confusion_'+method+'.csv',[
                    {'true_class_id':i,**{str(j):int(n) for j,n in enumerate(line)}}
                    for i,line in enumerate(matrix) if i in IDS])
        results[method]=sections
    write_csv('classification_by_product.csv',detail)
    save(OUT/'classification.json',results)
    print('fit',[(m,round(results[m]['validation']['macro_f1'],3)) for m in FITTED],flush=True)

def models():
    base=OUT/'models'
    return {name:joblib.load(base/(name+'.joblib')) for name in FITTED} | {
        'previous18':joblib.load(R2/'logistic_balanced.joblib')}

def classification(method,X,text,estimators):
    if not len(X):
        return np.empty(0,dtype=int), np.empty(0)
    if method in estimators:
        e=estimators[method]
        prob=e.predict_proba(X)
        return e.classes_[prob.argmax(axis=1)],prob.max(axis=1)
    candidates=list(range(20)) if method=='zero20' else list(IDS)
    scores=X@text[candidates].T
    return np.array(candidates)[scores.argmax(axis=1)],np.ones(len(X))

if __name__=='__main__':
    fit()
