import json,copy,threading,urllib.request,urllib.error,io,zipfile,uuid,hashlib,sys
from pathlib import Path
from http.server import ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parent));import server as m
O=Path(__file__).resolve().parent;workspace=m.DEFAULT/'tests'/uuid.uuid4().hex;cat=m.initialize(workspace);st=m.Store(workspace,cat);http=ThreadingHTTPServer(('127.0.0.1',0),m.handler_for(cat,st));threading.Thread(target=http.serve_forever,daemon=True).start();url=f'http://127.0.0.1:{http.server_port}';checks={}
def req(path,payload=None):
 try:
  data=json.dumps(payload).encode() if payload is not None else None
  with urllib.request.urlopen(urllib.request.Request(url+path,data=data,headers={'Content-Type':'application/json'}),timeout=10) as r:return r.status,r.read()
 except urllib.error.HTTPError as e:return e.code,e.read()
try:
 state=st.read();sid=cat['samples'][0]['id'];checks['catalog_12_and_classes_0_19']=len(cat['samples'])==12 and [x['class_id'] for x in cat['classes']]==list(range(20));checks['zero_auto_completed']=not any(v['checks']['recheck_done'] for v in state['reviews'].values());checks['images_hash_match']=all(hashlib.sha256(req(r['image_url'])[1]).hexdigest()==r['sha256'] for r in cat['samples'])
 reviews=copy.deepcopy(state['reviews']);reviews[sid]['boxes']=[{'class_id':0,'x':.4,'y':.4,'w':.2,'h':.2},{'class_id':19,'x':.7,'y':.7,'w':.1,'h':.1}];reviews[sid]['note']='TEST ONLY class/move/add/delete serialization';reviews[sid]['status']='hold';reviews[sid]['checks'].update(image_seen=True,labels_seen=True,recheck_done=True)
 payload={'dataset_id':m.DATASET,'base_revision':0,'reviews':reviews};code,raw=req('/api/reviews',payload);doc=json.loads(raw);assert code==200,(code,doc);checks['class_boxes_completion_save']=doc['reviews'][sid]['boxes']==reviews[sid]['boxes'] and doc['reviews'][sid]['checks']['recheck_done'];checks['disk_reload']=m.Store(workspace,cat).read()==doc
 _,raw=req('/api/labels.zip');z=zipfile.ZipFile(io.BytesIO(raw));checks['yolo_draft_saved']=z.read('labels_draft/'+sid+'.txt').decode().startswith('0 0.40000000')
 checks['history_preserved']=len(list((workspace/'history').glob('*/reviews.json')))==1;checks['stale_save_rejected']=req('/api/reviews',payload)[0]==409
 bad=copy.deepcopy(payload);bad['base_revision']=1;bad['reviews'][sid]['boxes'][0]['class_id']=20;checks['invalid_class_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(payload);bad['base_revision']=1;bad['reviews'][sid]['boxes'][0]['w']=2;checks['outside_box_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(payload);bad['base_revision']=1;bad['reviews'][sid]['checks']['image_seen']=False;checks['unseen_completion_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(payload);bad['base_revision']=1;bad['reviews'][sid]['training_approved']=True;checks['training_approval_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(payload);bad['base_revision']=1;del bad['reviews'][sid];checks['partial_import_rejected']=req('/api/reviews',bad)[0]==422
 checks['original_dataset_import_rejected']=req('/api/reviews',dict(payload,dataset_id='bread53-v2-20261116'))[0]==422
 checks['no_original_review_route']=req('/../../data/bread20_review_workspace/reviews.json')[0]==404
 report={'checks':checks,'all_passed':all(checks.values()),'isolated_test_workspace':str(workspace),'production_completion_modified':False};(O/'http_tests.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));assert report['all_passed']
finally:http.shutdown();http.server_close()
