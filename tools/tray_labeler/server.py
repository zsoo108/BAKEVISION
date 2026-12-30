"""Local real-tray upload/annotation adapter. No model or external API imports."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import importlib.util,json,copy,hashlib,io,base64,re,uuid,os,argparse,warnings,zipfile,threading
from urllib.parse import urlsplit
from http.server import ThreadingHTTPServer
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;DEFAULT=ROOT/'data/real_tray_workspace_v1';DATASET='real-tray-v1'
spec=importlib.util.spec_from_file_location('tray_base',ROOT/'tools/bread_review/server.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base);base.DATASET=DATASET;base.CHECKS+=['recheck_done']

def sha(data):return hashlib.sha256(data).hexdigest()
def dhash(im):
 pixels=im.convert('L').resize((9,8)).load();return sum(int(pixels[x+1,y]>pixels[x,y])<<(y*8+x) for y in range(8) for x in range(8))
def atomic_json(path,value):
 tmp=path.with_name('.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('w',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def corpus_index():
 result=[]
 p=ROOT/'artifacts/yolo_readiness_20261117_v1/existing_index.json'
 for r in json.loads(p.read_text()):result.append({'sha256':r['sha256'],'dhash':r['dhash'],'id':r['path']})
 cat=json.loads((ROOT/'data/bread20_review_workspace/catalog_snapshot.json').read_text())
 for r in cat['samples']:
  with Image.open(ROOT/r['image_path']) as im:h=dhash(im)
  result.append({'sha256':r['sha256'],'dhash':h,'id':r['id']})
 return result

class UploadProblem(ValueError):
 def __init__(self,code,message,fields=None):
  super().__init__(message);self.code=code;self.fields=fields or []

class Store(base.Store):
 def __init__(self,workspace,existing=None):
  workspace=Path(workspace).resolve()
  if not workspace.is_relative_to(DEFAULT):raise ValueError('Only the new real-tray workspace is writable')
  workspace.mkdir(parents=True,exist_ok=True);self.catalog_file=workspace/'catalog_snapshot.json'
  if self.catalog_file.exists():cat=json.loads(self.catalog_file.read_text())
  else:
   cat={'dataset_id':DATASET,'samples':[],'classes':json.loads((ROOT/'data/bread20_preparation/classes.json').read_text())['classes'],'requested_priority_count':0,'actual_priority_count':0,'notice':'실제 촬영 사진 전용 작업공간 · 이미지별 박스는 직접 작성 · 검수 완료와 학습 최종 승인은 별개입니다.','training_approved':False}
   atomic_json(self.catalog_file,cat)
  super().__init__(workspace,cat);self.existing=corpus_index() if existing is None else existing
  for folder in ['originals','images','uploads']: (self.path/folder).mkdir(exist_ok=True)
 def refresh_lookup(self):self.ids={s['id'] for s in self.catalog['samples']};self.lookup={s['id']:s for s in self.catalog['samples']}
 def validate(self,reviews):
  if not isinstance(reviews,dict):raise ValueError('Invalid reviews')
  if not set(self.read()['reviews']).issubset(reviews):raise ValueError('Existing reviews cannot be removed')
  clean={};items=list(reviews.items())
  for i in range(0,len(items),53):clean.update(super().validate(dict(items[i:i+53])))
  for sid,r in clean.items():
   if r['checks']['recheck_done']:
    if r['status']=='unreviewed' or not r['checks']['image_seen'] or not r['checks']['labels_seen']:raise ValueError('완료 전 이미지·라벨과 판정을 직접 확인하세요.')
    if r['status']=='fit':
     if not r['boxes'] or not all(r['checks'][k] for k in base.CHECKS):raise ValueError('적합 완료에는 모든 확인 항목과 개별 박스가 필요합니다.')
     for i,a in enumerate(r['boxes']):
      for b in r['boxes'][:i]:
       ax,ay,aw,ah=[a[k] for k in ['x','y','w','h']];bx,by,bw,bh=[b[k] for k in ['x','y','w','h']]
       inter=max(0,min(ax+aw/2,bx+bw/2)-max(ax-aw/2,bx-bw/2))*max(0,min(ay+ah/2,by+bh/2)-max(ay-ah/2,by-bh/2))
       if inter and inter/(aw*ah+bw*bh-inter)>=.95:raise ValueError('거의 같은 위치의 중복 박스를 확인하세요.')
     kinds={b['class_id'] for b in r['boxes']};row=self.lookup[sid]
     if row['scene_type']=='unknown':raise ValueError('미확인 장면은 적합 완료할 수 없습니다.')
     if row['scene_type']=='mixed' and len(kinds)<2:raise ValueError('혼합 트레이는 서로 다른 클래스가2종 이상이어야 합니다.')
     if row['scene_type']=='same' and (len(r['boxes'])<2 or len(kinds)!=1):raise ValueError('동종 다중 사진의 클래스·개수를 확인하세요.')
    elif not r['note'].strip():raise ValueError('보류/제외 사유를 기록하세요.')
  return clean
 def save(self,payload):
  with self.lock:return super().save(payload)
 def upload(self,payload):
  missing=[field for key,field in [('own_photo','own-photo'),('rights_confirmed','photo-rights')] if payload.get(key) is not True]
  if missing:raise UploadProblem('confirmation_required','본인 촬영 확인과 사용권 확인을 모두 체크하세요.',missing)
  group=payload.get('scene_group','');split=payload.get('split');scene_type=payload.get('scene_type');author=payload.get('author','')
  if not isinstance(group,str) or not re.fullmatch(r'[A-Za-z0-9_-]{3,80}',group):raise UploadProblem('invalid_scene_group','촬영 그룹을 영문·숫자·_·- 3~80자로 입력하세요. 예: tray_20261117_01',['scene-group'])
  if split not in ['train','val','test'] or scene_type not in ['mixed','same','single','unknown']:raise UploadProblem('invalid_split_or_scene','학습·검증·독립 테스트 분할과 장면 유형을 선택하세요.',['upload-split','scene-type'])
  if not isinstance(author,str) or not 1<=len(author.strip())<=100:raise UploadProblem('author_required','촬영자 별칭은 필수입니다. 1~100자로 입력하세요.',['photo-author'])
  try:
   content=base64.b64decode(payload['image_base64'],validate=True)
   if not 0<len(content)<=15_000_000:raise UploadProblem('image_size_limit','사진은 최대15MB이며 빈 파일은 등록할 수 없습니다.',['tray-file'])
   with warnings.catch_warnings():
    warnings.simplefilter('error',Image.DecompressionBombWarning)
    with Image.open(io.BytesIO(content)) as src:
     if src.format not in ['JPEG','PNG']:raise UploadProblem('unsupported_image','JPG/PNG만 지원합니다. HEIC/WebP 등은 변환한 사본을 선택하세요.',['tray-file'])
     if src.width*src.height>20_000_000:raise UploadProblem('image_pixel_limit',f'사진 크기{src.width}×{src.height}px는 최대2,000만화소를 넘습니다. 줄인 사본을 선택하세요.',['tray-file'])
     fmt=src.format;src.load();im=ImageOps.exif_transpose(src).convert('RGB');original_size=src.size
  except UploadProblem:raise
  except Exception as e:raise UploadProblem('invalid_image','사진을 읽지 못했습니다. 손상되지 않은 JPG/PNG 파일을 선택하세요.',['tray-file']) from e
  h=dhash(im);buffer=io.BytesIO();im.save(buffer,'JPEG',quality=95);display=buffer.getvalue();rawhash=sha(content);digest=sha(display)
  with self.lock:
   for r in self.catalog['samples']:
    if r['scene_group']==group and r['split']!=split:raise base.Conflict('같은 촬영 그룹은 다른 분할에 넣을 수 없습니다. 독립 테스트는 학습으로 이동할 수 없습니다.')
    if rawhash==r['original_sha256'] or digest==r['sha256']:raise base.Conflict('이미 업로드한 동일 이미지입니다: '+r['id'])
    if (h^r['dhash']).bit_count()<=4 and r['scene_group']!=group:raise base.Conflict('유사 이미지가 다른 촬영 그룹에 있습니다: '+r['scene_group']+' / '+r['split'])
   for e in self.existing:
    if rawhash==e['sha256'] or digest==e['sha256'] or (h^e['dhash']).bit_count()<=4:raise base.Conflict('기존 데이터와 동일/유사 후보입니다. 독립 사용자 촬영 자료인지 별도 확인하세요.')
   sid='tray_'+uuid.uuid4().hex[:16];raw=self.path/'originals'/(sid+('.jpg' if fmt=='JPEG' else '.png'));image=self.path/'images'/(sid+'.jpg')
   raw.write_bytes(content);image.write_bytes(display)
   row={'id':sid,'class_id':None,'name':'mixed_tray','filename':str(payload.get('filename','photo'))[:200],'image_path':image.relative_to(ROOT).as_posix(),'original_path':raw.relative_to(ROOT).as_posix(),'original_sha256':rawhash,'sha256':digest,'dhash':h,'width':im.width,'height':im.height,'original_size':original_size,'image_url':'/media/'+sid,'thumbnail_url':'/thumb/'+sid,'source_url':'/original/'+sid,'license':'사용자 촬영·사용권 직접 확인 (외부 공개 라이선스는 아님)','license_url':'/api/catalog','author':author.strip(),'scene_group':group,'split':split,'scene_type':scene_type,'image_kind':'user_attested_real_photo','priority':False,'prior_review':{'status':'not_reviewed','note':'사용자 업로드,자동 라벨 없음'},'automated_review':{'decode_ok':True,'sha256_matches':True,'near_duplicate_threshold':4},'original_boxes':[],'prior_draft_boxes':[],'starter_boxes':[],'initial_boxes':[],'training_approved':False,'uploaded_at':base.now()}
   cat=copy.deepcopy(self.catalog);cat['samples'].append(row);atomic_json(self.path/'uploads'/(sid+'.json'),row);atomic_json(self.catalog_file,cat)
   self.catalog.update(cat);self.refresh_lookup();return row
 def summary(self):
  reviews=self.read()['reviews'];out={'images':len(self.catalog['samples']),'approved_for_training':0,'classes':self.catalog['classes'],'splits':{s:{'images':0,'completed_fit_images':0,'mixed_completed_images':0,'draft_objects':{},'completed_objects':{}} for s in ['train','val','test']}}
  for row in self.catalog['samples']:
   part=out['splits'][row['split']];part['images']+=1;r=reviews.get(row['id'],{});done=r.get('status')=='fit' and r.get('checks',{}).get('recheck_done') is True
   if done:part['completed_fit_images']+=1;part['mixed_completed_images']+=row['scene_type']=='mixed'
   for b in r.get('boxes',[]):
    k=str(b['class_id']);part['draft_objects'][k]=part['draft_objects'].get(k,0)+1
    if done:part['completed_objects'][k]=part['completed_objects'].get(k,0)+1
  return out
 def export_partition(self,split):
  with self.lock:
   state=self.read();manifest=[];buffer=io.BytesIO()
   with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for row in self.catalog['samples']:
     r=state['reviews'].get(row['id'],{})
     if row['split']!=split or r.get('status')!='fit' or not r.get('checks',{}).get('recheck_done'):continue
     self.validate({**state['reviews'],row['id']:r})
     data=(ROOT/row['image_path']).read_bytes()
     if sha(data)!=row['sha256']:raise ValueError('이미지 해시 불일치')
     sid=row['id'];z.writestr(f'{split}/images/{sid}.jpg',data);z.writestr(f'{split}/labels/{sid}.txt',''.join(f'{b["class_id"]} {b["x"]:.8f} {b["y"]:.8f} {b["w"]:.8f} {b["h"]:.8f}\n' for b in r['boxes']))
     manifest.append({'source':row,'review':r,'review_revision':state['revision']})
    z.writestr('manifest.json',json.dumps({'dataset_id':DATASET,'split':split,'user_reviewed_only':True,'training_approved':False,'records':manifest},ensure_ascii=False,indent=2))
    z.writestr('NOTICE.txt','User-reviewed draft only. Test partition must never be used for training. Final dataset approval is pending.')
   return buffer.getvalue()

def handler_for(store):
 Parent=base.handler_for(store.catalog,store)
 class Handler(Parent):
  def do_GET(self):
   path=urlsplit(self.path).path
   try:
    if path in ['/','/index.html']:return self.send(200,web_html().encode(),'text/html; charset=utf-8')
    if path=='/app.js':return self.send(200,web_script().encode(),'text/javascript; charset=utf-8')
    if path=='/style.css':return self.send(200,(base.WEB/'style.css').read_bytes()+b'\n.upload-panel [aria-invalid=true]{outline:2px solid #b42318;outline-offset:2px}[data-theme=dark] #upload-status[role=alert]{color:#fda29b!important}\n.upload-panel{margin:12px 24px;padding:16px;background:var(--card);border:1px solid var(--line);border-radius:10px}.upload-grid{display:flex;gap:12px;flex-wrap:wrap}.upload-grid label{min-width:160px}.coverage{overflow:auto;margin:12px 24px}.coverage table{border-collapse:collapse;width:100%}.coverage td,.coverage th{padding:7px;border:1px solid var(--line)}','text/css; charset=utf-8')
    if path=='/api/summary':return self.send(200,store.summary())
    if path=='/api/labels.zip':return self.send(422,{'error':'분할별 ZIP을 선택하세요.'})
    match=re.fullmatch('/api/export/(train|val|test)\\.zip',path)
    if match:return self.send(200,store.export_partition(match[1]),'application/zip')
    if path.startswith(('/media/','/thumb/','/original/')):
     sid=path.rsplit('/',1)[1];row=store.lookup.get(sid)
     if not row:return self.send(404,{'error':'Unknown image'})
     if path.startswith('/original/'):p=ROOT/row['original_path'];return self.send(200,p.read_bytes(),'image/png' if p.suffix=='.png' else 'image/jpeg')
     data=(ROOT/row['image_path']).read_bytes()
     if path.startswith('/thumb/'):
      with Image.open(io.BytesIO(data)) as im:im.thumbnail((420,280));b=io.BytesIO();im.save(b,'JPEG');data=b.getvalue()
     return self.send(200,data,'image/jpeg')
    return super().do_GET()
   except (ValueError,KeyError) as e:return self.send(422,{'error':str(e)})
  def upload_reply(self,status,body,request_id):
   body=dict(body,request_id=request_id)
   # No image bytes, Base64, names, group values, keys, or request bodies in logs.
   try:
    with store.lock:
     event={'time':base.now(),'request_id':request_id,'status':status,'code':body.get('code','ok')}
     with (store.path/'upload_events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(event)+'\n')
   except OSError:pass
   return self.send(status,body)
  def do_POST(self):
   if urlsplit(self.path).path!='/api/upload':return super().do_POST()
   rid=uuid.uuid4().hex[:12];host=self.headers.get('Host','');expected='http://'+host
   if host not in [f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'] or self.headers.get('Origin') not in [None,expected]:return self.upload_reply(403,{'error':'같은 로컬 서버 화면에서 등록하세요.','code':'origin_rejected'},rid)
   if not self.headers.get('Content-Type','').startswith('application/json'):return self.upload_reply(415,{'error':'JSON 요청이 필요합니다. 화면을 새로고침하세요.','code':'content_type_rejected'},rid)
   try:
    n=int(self.headers.get('Content-Length','0'))
    if not 0<n<=21_000_000:return self.upload_reply(413,{'error':'사진은 최대15MB입니다.','code':'upload_size_limit','fields':['tray-file']},rid)
    value=json.loads(self.rfile.read(n))
    if not isinstance(value,dict):raise ValueError('JSON object required')
    return self.upload_reply(201,dict(store.upload(value),code='uploaded'),rid)
   except UploadProblem as e:return self.upload_reply(422,{'error':str(e),'code':e.code,'fields':e.fields},rid)
   except base.Conflict as e:return self.upload_reply(409,{'error':str(e),'code':'duplicate_or_group_conflict'},rid)
   except (ValueError,KeyError,TypeError):return self.upload_reply(422,{'error':'사진 등록 요청 형식이 잘못됐습니다. 화면을 새로고침하고 다시 선택하세요.','code':'invalid_request'},rid)
   except OSError:return self.upload_reply(503,{'error':'저장 폴더 쓰기에 실패해 등록되지 않았습니다. 서버의 폴더 권한과 디스크 공간을 확인하세요.','code':'storage_write_failed'},rid)
   except Exception:return self.upload_reply(500,{'error':'서버 처리 오류로 등록되지 않았습니다. 확인번호로 서버 기록을 확인하세요.','code':'upload_internal_error'},rid)

 return Handler

def web_html():
 s=(base.WEB/'index.html').read_text(encoding='utf8');panel=(HERE/'upload_panel.html').read_text(encoding='utf8')
 s=s.replace('<main>',panel+'<main>',1).replace('전체 53장 보기','업로드 사진 전체 보기').replace('이미지 검수 작업실','실제 트레이 라벨링').replace('수동 후보 우선','우선 대상만')
 s=s.replace('id="priority" checked','id="priority"').replace('저장된 YOLO 초안 ZIP','검수완료 학습용 ZIP')
 s=s.replace('<div id="metadata"','<div id="tray-counts" class="notice"></div><div id="metadata"',1)
 s=s.replace('<label>클래스<select id="class-filter">','<label>분할<select id="split-filter"><option value="">전체</option><option value="train">학습용</option><option value="val">검증용</option><option value="test">독립 테스트</option></select></label><label>클래스<select id="class-filter">',1)
 s=s.replace('<script src="/app.js">','<script>window.addEventListener("error",function(e){var p=document.getElementById("upload-status");if(p)p.textContent="화면 오류: "+e.message+" · Ctrl+F5로 새로고침하세요.";});</script><script src="/app.js">')
 return s

def web_script():
 s=(base.WEB/'app.js').read_text(encoding='utf8')
 s=s.replace("\nlet catalog,","\ncheckNames.recheck_done='검수 완료 (모든 수정 후 마지막에 체크)';\nlet catalog,",1)
 s=s.replace("function changed(){dirty=true;", "function changed(invalidate=true){if(invalidate&&work){work.checks.recheck_done=false;const q=document.querySelector('[data-check=recheck_done]');if(q)q.checked=false;}dirty=true;",1)
 s=s.replace('work.checks[i.dataset.check]=i.checked;changed();',"work.checks[i.dataset.check]=i.checked;changed(i.dataset.check!=='recheck_done');")
 start=s.index('function stats(){');end=s.index('function filtered()',start)
 s=s[:start]+"function stats(){let done=catalog.samples.filter(r=>state.reviews[r.id]?.checks?.recheck_done).length;$('stats').innerHTML=[['실제 촬영 업로드',catalog.samples.length],['검수 완료',done],['미완료',catalog.samples.length-done],['학습 최종 승인',0]].map(([a,b])=>`<div class=\"stat\">${a}<b>${b}</b></div>`).join('');$('class-counts').textContent='분할은 촬영 그룹에 고정됩니다.';}\n"+s[end:]
 s=s.replace("(!$('class-filter').value||r.class_id===Number($('class-filter').value))","(!$('class-filter').value||(state.reviews[r.id]?.boxes||[]).some(b=>b.class_id===Number($('class-filter').value)))")
 s=s.replace("filter(r=>(!$('priority')","filter(r=>(!$('split-filter').value||r.split===$('split-filter').value)&&(!$('priority')",1)
 s=s.replace('a.class_id-b.class_id','a.id.localeCompare(b.id)')
 s=s.replace("catalog.classes.find(c=>c.class_id===r.class_id).display_name","'실제 트레이'")
 s=s.replace("catalog.classes.find(c=>c.class_id===current.class_id).display_name","'실제 트레이'")
 s=s.replace('${r.class_id} · ${esc(', '${esc(').replace('${current.class_id} · ${', '${')
 s=s.replace("$('box-class').value=current.class_id;","$('box-class').value=0;",1)
 s=s.replace('const target=[8,11,13,17,19];','const target=Array.from({length:20},(_,i)=>i);')
 s=s.replace("openSample(filtered()[0].id,true);","const wanted=new URLSearchParams(location.search).get('image');if(filtered().length)openSample(catalog.samples.some(r=>r.id===wanted)?wanted:filtered()[0].id,true);else{gallery();$('empty').textContent='사진을 업로드하면 개별 빵 박스를 작성할 수 있습니다.';}",1)
 s=s.replace("['priority','class-filter','state-filter','search']","['split-filter','priority','class-filter','state-filter','search']")
 s=s.replace("$('priority').checked=false;$('class-filter')","$('priority').checked=false;$('split-filter').value='';$('class-filter')")
 s=s.replace("fetch('/api/labels.zip')","fetch('/api/export/train.zip')").replace("'bread-yolo-drafts.zip'","'real-tray-train-drafts.zip'")
 s=s.replace("catalog.samples.filter(r=>r.class_id===id).length","catalog.samples.filter(r=>(state.reviews[r.id]?.boxes||[]).some(b=>b.class_id===id)).length")
 s=s.replace("<b>${esc('실제 트레이')}</b>","<b>${esc(r.filename)}</b>")
 s=s.replace("$('sample-name').textContent=`${'실제 트레이'}`;","$('sample-name').textContent=current.filename;")
 s=s.replace("r.id.includes($('search').value.trim())","(r.id+' '+r.filename+' '+r.scene_group).includes($('search').value.trim())")
 # Reload/import may have no samples; prevent an empty catalog crash.
 s=s.replace("openSample(current?.id||catalog.samples[0].id,true);","if(catalog.samples.length)openSample(current?.id||catalog.samples[0].id,true);else gallery();")
 s=s.replace("$('metadata').innerHTML=","$('tray-counts').textContent=`촬영 그룹 ${current.scene_group} · 분할 ${current.split} (고정) · ${current.scene_type}`;$('metadata').innerHTML=",1)
 s=s.replace("function renderBoxes(){if(!current)return;","function renderBoxes(){if(!current)return;let tally={};work.boxes.forEach(b=>tally[b.class_id]=(tally[b.class_id]||0)+1);$('tray-counts').textContent=`그룹 ${current.scene_group} · ${current.split} (고정) · ${work.boxes.length}개 / ${Object.keys(tally).length}종 · `+Object.entries(tally).map(([c,n])=>`${catalog.classes.find(x=>x.class_id===Number(c))?.display_name} ${n}개`).join(', ');",1)
 s=s.replace("message(`로드 완료 · 디스크 revision", "message(`${new URLSearchParams(location.search).get('uploaded')==='1'&&current?.id===wanted?'사진 등록 완료 · ':''}로드 완료 · 디스크 revision")
 return s+'\n'+(HERE/'upload.js').read_text(encoding='utf8')

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8769);p.add_argument('--workspace',type=Path,default=DEFAULT);a=p.parse_args();store=Store(a.workspace);http=ThreadingHTTPServer(('127.0.0.1',a.port),handler_for(store));print(f'Real tray labeler: http://127.0.0.1:{http.server_port}/ | Ctrl+C to stop',flush=True)
 try:http.serve_forever()
 except KeyboardInterrupt:pass
 finally:http.server_close()
if __name__=='__main__':main()
