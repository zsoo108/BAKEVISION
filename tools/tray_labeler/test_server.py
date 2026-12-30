"""All uploads below are synthetic TEST FIXTURES in a separate test workspace."""
import sys,io,json,threading,urllib.request,urllib.error,base64,random,copy,uuid,zipfile
from pathlib import Path
from http.server import ThreadingHTTPServer
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent));import server as m
O=Path(__file__).resolve().parent;W=m.DEFAULT/'tests'/uuid.uuid4().hex;store=m.Store(W,existing=[]);http=ThreadingHTTPServer(('127.0.0.1',0),m.handler_for(store));threading.Thread(target=http.serve_forever,daemon=True).start();url=f'http://127.0.0.1:{http.server_port}';checks={}
def req(path,payload=None,headers=None):
 try:
  data=json.dumps(payload).encode() if payload is not None else None
  with urllib.request.urlopen(urllib.request.Request(url+path,data=data,headers=headers or {'Content-Type':'application/json'}),timeout=15) as r:return r.status,r.read()
 except urllib.error.HTTPError as e:return e.code,e.read()
def image(seed,rotate=False):
 rng=random.Random(seed);im=Image.frombytes('RGB',(160,96),rng.randbytes(160*96*3));b=io.BytesIO();exif=Image.Exif()
 if rotate:exif[274]=6
 im.save(b,'JPEG',quality=93,exif=exif);return b.getvalue()
def payload(data,group,split='train',rotate=False):return {'filename':'TEST_ONLY.jpg','image_base64':base64.b64encode(data).decode(),'scene_group':group,'split':split,'scene_type':'mixed','author':'AUTOMATED TEST ONLY','own_photo':True,'rights_confirmed':True}
def save_review(sid):
 state=store.read();reviews=copy.deepcopy(state['reviews']);reviews[sid]={'status':'fit','note':'TEST ONLY','reviewer':'AUTOMATED TEST ONLY','checks':dict.fromkeys(m.base.CHECKS,True),'boxes':[{'class_id':0,'x':.25,'y':.3,'w':.2,'h':.2},{'class_id':1,'x':.7,'y':.7,'w':.2,'h':.2}],'training_approved':False};code,raw=req('/api/reviews',{'dataset_id':m.DATASET,'base_revision':state['revision'],'reviews':reviews});assert code==200,(code,raw);return json.loads(raw)
try:
 checks['empty_catalog_and_html']=json.loads(req('/api/catalog')[1])['samples']==[] and b'tray-file' in req('/')[1]
 a=image(4);code,raw=req('/api/upload',payload(a,'scene_train'));assert code==201,(code,raw);one=json.loads(raw);checks['upload_original_bytes_preserved']=req(one['source_url'])[1]==a
 checks['duplicate_image_rejected']=req('/api/upload',payload(a,'scene_other'))[0]==409
 checks['same_group_different_split_rejected']=req('/api/upload',payload(image(8),'scene_train','test'))[0]==409
 near=Image.open(io.BytesIO(a)).convert('RGB');near.putpixel((0,0),(255,0,0));buf=io.BytesIO();near.save(buf,'PNG');checks['near_image_different_group_rejected']=req('/api/upload',payload(buf.getvalue(),'scene_other','test'))[0]==409
 p=payload(image(1),'bad_rights');p['own_photo']=False;checks['missing_rights_rejected']=req('/api/upload',p)[0]==422
 prior=image(77);store.existing=[{'sha256':m.sha(prior),'dhash':m.dhash(Image.open(io.BytesIO(prior))),'id':'TEST_EXISTING_CORPUS'}];checks['old_dataset_duplicate_rejected']=req('/api/upload',payload(prior,'old_corpus'))[0]==409;store.existing=[]
 checks['bad_image_rejected']=req('/api/upload',payload(b'broken','broken_photo'))[0]==422
 second=image(12,True);code,raw=req('/api/upload',payload(second,'scene_test','test'));assert code==201,(code,raw);two=json.loads(raw);checks['exif_normalized_preserving_raw']=two['width']==96 and two['height']==160 and req(two['source_url'])[1]==second
 doc=save_review(one['id']);doc=save_review(two['id']);checks['multiple_class_boxes_saved']=doc['reviews'][one['id']]['boxes'][1]['class_id']==1
 checks['disk_reopen_reviews_catalog_images']=m.Store(W,existing=[]).read()==doc and len(m.Store(W,existing=[]).catalog['samples'])==2 and req(two['image_url'])[0]==200
 checks['test_split_cannot_be_overwritten_in_review']=store.lookup[two['id']]['split']=='test'
 checks['yolo_labels_on_disk']=len(list((W/'history').glob('*/labels_draft/*.txt')))>=2
 for split,expected in [('train',one['id']),('test',two['id'])]:
  code,data=req('/api/export/'+split+'.zip');assert code==200,(code,data)
  with zipfile.ZipFile(io.BytesIO(data)) as z:
   manifest=json.loads(z.read('manifest.json'));checks[split+'_export_role_isolated']=len(manifest['records'])==1 and manifest['records'][0]['source']['id']==expected and all(n.startswith(split+'/') or n in ['manifest.json','NOTICE.txt'] for n in z.namelist())
 code,data=req('/api/summary');summary=json.loads(data);checks['independent_test_class_coverage']=summary['splits']['test']['completed_objects']=={'0':1,'1':1} and summary['splits']['train']['completed_objects']=={'0':1,'1':1} and summary['approved_for_training']==0
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);bad['reviews'][one['id']]['boxes'][0]['class_id']=20;checks['class20_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);bad['reviews'][one['id']]['boxes'][0]['w']=2;checks['bad_coordinate_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);bad['reviews'][one['id']]['training_approved']=True;checks['auto_approval_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);bad['reviews'][one['id']]['boxes'][1]['class_id']=0;checks['false_mixed_scene_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);del bad['reviews'][one['id']];checks['review_deletion_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);bad['reviews'][one['id']]['boxes'].append(copy.deepcopy(bad['reviews'][one['id']]['boxes'][0]));checks['duplicate_boxes_rejected']=req('/api/reviews',bad)[0]==422
 bad=copy.deepcopy(doc);bad.update(base_revision=doc['revision']);bad['reviews'][two['id']]['source_record']['split']='train';code,raw=req('/api/reviews',bad);checks['review_payload_cannot_reassign_test_split']=code==200 and store.lookup[two['id']]['split']=='test'
 checks['cross_origin_upload_rejected']=req('/api/upload',payload(image(60),'foreign'),{'Content-Type':'application/json','Origin':'https://invalid.example'})[0]==403
 checks['path_traversal_rejected']=req('/../../models/best.pt')[0]==404
 report={'all_passed':all(checks.values()),'checks':checks,'test_workspace':str(W),'synthetic_fixtures_only':True,'real_photos_acquired_in_test':0,'production_records_changed':False};(O/'http_tests.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));assert report['all_passed']
finally:http.shutdown();http.server_close()
