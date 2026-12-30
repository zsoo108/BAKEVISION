"""HTTP integration checks in an isolated retained test workspace."""
import copy
import hashlib
import importlib.util
import io
import json
import threading
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from PIL import Image

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('review_server',HERE/'server.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def main():
    catalog=m.load_catalog();workspace=m.ROOT/'data/bread20_review_workspace/tests'/uuid.uuid4().hex
    store=m.Store(workspace,catalog)
    http=ThreadingHTTPServer(('127.0.0.1',0),m.handler_for(catalog,store))
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{http.server_port}';checks={}
    def request(path,payload=None,headers=None):
        data=json.dumps(payload).encode() if payload is not None else None
        req=urllib.request.Request(base+path,data=data,headers=headers or {'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=20) as r:return r.status,r.read()
        except urllib.error.HTTPError as e:return e.code,e.read()
    try:
        _,raw=request('/api/catalog');cat=json.loads(raw)
        counts={cid:sum(r['class_id']==cid for r in cat['samples']) for cid in [8,11,13,17,19]}
        checks['class_counts_10_10_15_10_8']=counts=={8:10,11:10,13:15,17:10,19:8}
        checks['priority_18_and_all_20_classes']=sum(r['priority'] for r in cat['samples'])==18 and [r['class_id'] for r in cat['classes']]==list(range(20))
        checks['all_53_originals_http_hash_match']=all(request(r['image_url'])[0]==200 and hashlib.sha256(request(r['image_url'])[1]).hexdigest()==r['sha256'] for r in cat['samples'])
        checks['all_53_thumbnails_decode']=True
        for r in cat['samples']:
            status,raw=request(r['thumbnail_url']);assert status==200
            with Image.open(io.BytesIO(raw)) as im:im.load()
        sid=cat['samples'][0]['id']
        review={'status':'hold','note':'TEST ONLY: 한글 메모 저장·복원','reviewer':'automated integration test','checks':{},'boxes':[{'class_id':0,'x':.4,'y':.5,'w':.2,'h':.3},{'class_id':19,'x':.75,'y':.7,'w':.1,'h':.1}]}
        payload={'dataset_id':m.DATASET,'base_revision':0,'reviews':{sid:review}}
        status,raw=request('/api/reviews',payload);doc=json.loads(raw)
        checks['save_roundtrip_and_source_provenance']=status==200 and doc['reviews'][sid]['note']==review['note'] and doc['reviews'][sid]['source_record']['image_path']==cat['samples'][0]['image_path']
        restored=m.Store(workspace,catalog).read()
        checks['new_store_reopens_disk_state']=restored==doc
        history=list((workspace/'history').glob('*/labels_draft/*.txt'))
        checks['yolo_draft_on_disk']=len(history)==1 and history[0].read_text().splitlines()[0]=='0 0.40000000 0.50000000 0.20000000 0.30000000'
        status,raw=request('/api/labels.zip')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            checks['zip_contains_labels_and_metadata']=status==200 and f'labels_draft/{sid}.txt' in z.namelist() and 'review_manifest.json' in z.namelist()
        checks['stale_revision_rejected']=request('/api/reviews',payload)[0]==409
        badcases=[('class_20',lambda r:r['boxes'][0].update(class_id=20)),('class_fraction',lambda r:r['boxes'][0].update(class_id=1.5)),('class_bool',lambda r:r['boxes'][0].update(class_id=True)),('negative_size',lambda r:r['boxes'][0].update(w=-.1)),('outside',lambda r:r['boxes'][0].update(x=1.1)),('nan',lambda r:r['boxes'][0].update(x=float('nan'))),('unseen_fit',lambda r:r.update(status='fit')),('training_approval',lambda r:r.update(training_approved=True))]
        for name,edit in badcases:
            p=copy.deepcopy(payload);p['base_revision']=1;edit(p['reviews'][sid]);checks[name+'_rejected']=request('/api/reviews',p)[0]==422
        for status in ['fit','exclude']:
            p=copy.deepcopy(payload);p['base_revision']=store.read()['revision'];p['reviews'][sid]['status']=status;p['reviews'][sid]['checks']={'image_seen':True}
            result,raw=request('/api/reviews',p);checks[status+'_saved_but_not_training_approved']=result==200 and json.loads(raw)['reviews'][sid]['training_approved'] is False
        before=store.file.read_bytes();p['base_revision']=store.read()['revision'];p['reviews'][sid]['note']='failing write test'
        with patch.object(m.os,'replace',side_effect=OSError('simulated atomic write failure')):
            checks['failed_write_returns_error_and_preserves_state']=request('/api/reviews',p)[0]==500 and store.file.read_bytes()==before
        checks['cross_origin_rejected']=request('/api/reviews',p,{'Content-Type':'application/json','Origin':'https://example.invalid'})[0]==403
        checks['path_traversal_not_served']=request('/../../models/best.pt')[0]==404
        checks['nondict_payload_rejected']=request('/api/reviews',['invalid'])[0]==422
        report={'checks':checks,'all_passed':all(checks.values()),'test_workspace':str(workspace),'production_review_state_touched':False}
        (m.ROOT/'data/bread20_review_workspace/evidence/server_tests.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=True,indent=2));assert report['all_passed']
    finally:http.shutdown();http.server_close()


if __name__=='__main__':main()
