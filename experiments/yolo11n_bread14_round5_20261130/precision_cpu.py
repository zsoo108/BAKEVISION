"""Benchmark the existing local precision model using the same independent trays."""
import os
import sqlite3
import sys
import threading
import time

from prepare import IDS, OUT, ROOT, dump, open_image, test_scenes

os.environ['BAKERY_DINO_CHECKPOINT']=str(ROOT/'models/dino-clip/dino')
os.environ['BAKERY_CLIP_CHECKPOINT']=str(ROOT/'models/dino-clip/clip')
sys.path.insert(0,str(ROOT))
import psutil
import torch
from backend.services.dino_clip import DinoClip, photo_clip_configuration

def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    db=(ROOT/'backend/storage/bakery.sqlite3').as_uri()+'?mode=ro&immutable=1'
    with sqlite3.connect(db,uri=True) as conn:
        products=[dict(id=p,class_id=c,name=n,price=w) for p,c,n,w in
                  conn.execute('SELECT id,class_id,name,price FROM products ORDER BY class_id') if c in IDS]
    assert [p['class_id'] for p in products]==list(IDS)
    prompts,mapping=photo_clip_configuration()
    engine=DinoClip(clip_prompt_sets=prompts,class_ids=mapping)
    process=psutil.Process()
    stop=threading.Event()
    peak=[process.memory_info().rss]
    def sample():
        while not stop.wait(.05):
            peak[0]=max(peak[0],process.memory_info().rss)
    monitor=threading.Thread(target=sample,daemon=True)
    monitor.start()
    predictions={}
    try:
        engine.analyze((ROOT/'test_bread.jpg').read_bytes(),products)
        for row in test_scenes():
            path=ROOT/row['path']
            content=path.read_bytes()
            # The old public ROI is held in the source scene and is reused by each model.
            start=time.perf_counter()
            result=engine.analyze(content,products)
            seconds=time.perf_counter()-start
            items=[dict(box=d['box'],confidence=d['confidence'],
                        class_id=d['class_id'] if d['class_id'] is not None and not d['needs_review'] else -1)
                   for d in result['detections']]
            predictions[row['id']]=dict(items=items,seconds=seconds)
            print(row['id'],len(items),round(seconds,2),flush=True)
    finally:
        stop.set()
        monitor.join()
    folder=OUT/'predictions'
    folder.mkdir(exist_ok=True)
    dump(folder/'dino_clip_operations_0.json',dict(model='dino_clip_operations',size=0,coverage=list(IDS),
         predictions=predictions,peak_rss_mib=peak[0]/2**20,replay=None,source='fresh local CPU production photo pipeline'))

if __name__=='__main__':
    main()

