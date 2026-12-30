"""Verify protected weights, training logs and resumable epoch snapshots."""
import csv
import os
from collections import Counter

from prepare import IDS, NAMES, OUT, ROOT, dump, read, sha

os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch

def main():
    initial=read(OUT/'original_weights.json')
    checked={r['file']:sha(ROOT/'models'/r['file'])==r['sha256'] for r in initial}
    assert all(checked.values()),checked
    count=Counter()
    for line in read(OUT/'data_audit.json')['records']:
        for class_id in line['class_ids']:
            assert class_id in IDS
            if line['split']=='train':
                count[class_id]+=1
    assert set(count)==set(IDS)
    results=[]
    for run in sorted((OUT/'runs').iterdir()):
        with (run/'results.csv').open(newline='',encoding='utf8') as f:
            epochs=list(csv.DictReader(f))
        assert [int(r['epoch']) for r in epochs]==[1,2,3,4,5],run
        checkpoint=torch.load(run/'weights/epoch0.pt',map_location='cpu',weights_only=False)
        assert checkpoint['epoch']==0 and checkpoint['optimizer'],run
        best=torch.load(run/'weights/best.pt',map_location='cpu',weights_only=False)
        assert list(best['model'].names.values())==NAMES,run
        results.append(dict(run=run.name,epochs=5,optimizer_snapshot=True,
                            best_sha256=sha(run/'weights/best.pt')))
    assert len(results)==5
    dump(OUT/'verification.json',dict(original_weights_identical=checked,training_boxes=count,models=results))
if __name__=='__main__':
    main()

