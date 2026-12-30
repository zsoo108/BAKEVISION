"""12-image recheck adapter. Reuses original gallery; writes ONLY a new workspace."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import importlib.util,json,csv,copy,argparse,hashlib,re
from urllib.parse import urlsplit
from http.server import ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('original_gallery',ROOT/'tools/bread_review/server.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
DATASET='bread12-recheck-20261117-v1';base.DATASET=DATASET;base.CHECKS=base.CHECKS+['recheck_done']
DEFAULT=ROOT/'data/bread20_recheck_v1'
CSV=ROOT/'artifacts/colab_yolo_20261117_v1/bakevision_colab/review_required/recheck_12.csv'

def initialize(workspace):
 workspace=Path(workspace).resolve()
 if not workspace.is_relative_to(DEFAULT):raise ValueError('Only the separate recheck workspace is writable')
 workspace.mkdir(parents=True,exist_ok=True)
 snapshot=workspace/'catalog_snapshot.json'
 if snapshot.exists():return json.loads(snapshot.read_text(encoding='utf-8'))
 if (workspace/'reviews.json').exists():raise ValueError('Existing reviews without catalog: do not overwrite')
 old=json.loads((ROOT/'data/bread20_review_workspace/reviews.json').read_text(encoding='utf-8-sig'))
 with CSV.open(encoding='utf-8-sig') as f:issues={r['id']:r['note'] for r in csv.DictReader(f)}
 catalog=base.load_catalog();catalog['samples']=[r for r in catalog['samples'] if r['id'] in issues]
 assert len(catalog['samples'])==12
 seed={}
 for row in catalog['samples']:
  user=copy.deepcopy(old['reviews'][row['id']]);row['initial_boxes']=copy.deepcopy(user['boxes']);row['prior_draft_boxes']=copy.deepcopy(user['boxes']);row['priority']=True;row['recheck_reason']=issues[row['id']]
  row['prior_review']={'user_status':user['status'],'user_note':user.get('note',''),'user_checks':user.get('checks',{}),'source_revision':old['revision'],'assistant_recheck_reason':issues[row['id']]}
  seed[row['id']]={'status':'unreviewed','note':'','reviewer':'','checks':{k:False for k in base.CHECKS},'boxes':copy.deepcopy(user['boxes']),'label_state':'draft','training_approved':False,'reviewed_at':None,'source_record':copy.deepcopy(user['source_record'])}
 catalog.update(dataset_id=DATASET,actual_priority_count=12,requested_priority_count=12,notice='12장 전용 재검수 버전입니다. 기존 판정·라벨은 보존됩니다. 완료 체크와 학습 승인은 별개입니다.',baseline_revision=old['revision'])
 # New baseline snapshots only; never write to the original gallery workspace.
 (workspace/'baseline_reviews_snapshot.json').write_text(json.dumps(old,ensure_ascii=False,indent=2),encoding='utf-8')
 snapshot.write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf-8')
 doc={'schema_version':1,'dataset_id':DATASET,'revision':0,'reviews':seed,'training_approved':False}
 (workspace/'reviews.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
 return catalog

class Store(base.Store):
 def validate(self,reviews):
  if not isinstance(reviews,dict) or set(reviews)!=self.ids:raise ValueError('All 12 image records must be preserved')
  clean=super().validate(reviews)
  for sid,r in clean.items():
   if r['checks']['recheck_done']:
    if not r['checks']['image_seen'] or not r['checks']['labels_seen']:raise ValueError('완료 전 이미지·라벨 직접 확인을 체크하세요.')
    if r['status']=='unreviewed':raise ValueError('완료 전 적합·보류·제외 판정을 선택하세요.')
    if r['status']=='fit' and (not r['boxes'] or not r['checks']['class_correct'] or not r['checks']['objects_complete']):raise ValueError('적합 완료 전 클래스·개별 박스·모든 객체 확인이 필요합니다.')
    if r['status'] in ['hold','exclude'] and not r['note'].strip():raise ValueError('보류·제외 완료 사유를 적어 주세요.')
  return clean

def scripts():
 s=(base.WEB/'app.js').read_text(encoding='utf-8')
 s=s.replace("const checkNames={","const checkNames={recheck_done:'이번 재검수 완료 (직접 확인 후 체크)',",1)
 start=s.index('function stats(){');end=s.index('function filtered()',start)
 s=s[:start]+'''function stats(){let counts=Object.fromEntries(Object.keys(names).map(k=>[k,0]));catalog.samples.forEach(r=>counts[state.reviews[r.id]?.status||'unreviewed']++);let done=catalog.samples.filter(r=>state.reviews[r.id]?.checks?.recheck_done).length;$('stats').innerHTML=[['재검수 대상',catalog.samples.length],['이번 재검수 완료',done],['미완료',catalog.samples.length-done],['학습 승인',0]].map(([a,b])=>`<div class="stat">${a}<b>${b}</b></div>`).join('');$('class-counts').textContent=Object.entries(names).map(([k,n])=>`${n} ${counts[k]}장`).join(' · ');}
''' +s[end:]
 s=s.replace("function changed(){dirty=true;", "function changed(invalidate=true){if(invalidate&&work){work.checks.recheck_done=false;const c=document.querySelector('[data-check=recheck_done]');if(c)c.checked=false;}dirty=true;",1)
 s=s.replace('work.checks[i.dataset.check]=i.checked;changed();','work.checks[i.dataset.check]=i.checked;changed(i.dataset.check!==\'recheck_done\');')
 s=s.replace("filter(r=>(!$('priority')", "filter(r=>(!$('completion-filter').value||Boolean(state.reviews[r.id]?.checks?.recheck_done)===($('completion-filter').value==='done'))&&(!$('priority')",1)
 s=s.replace("$('metadata').innerHTML=", "$('recheck-reason').textContent=current.recheck_reason;$('metadata').innerHTML=",1)
 s=s.replace('<small>${r.priority?',"<small>${state.reviews[r.id]?.checks?.recheck_done?'재검수 완료':'미완료'} · ${r.priority?",1)
 s=s.replace("['priority','class-filter','state-filter','search']", "['completion-filter','priority','class-filter','state-filter','search']")
 s=s.replace("$('priority').checked=false;$('class-filter')", "$('priority').checked=false;$('completion-filter').value='';$('class-filter')")
 # Human completion is invalidated by any edits, including changing decision or boxes.
 return s

def html():
 s=(base.WEB/'index.html').read_text(encoding='utf-8')
 s=s.replace('전체 53장 보기','재검수 대상 12장 보기').replace('이미지 검수 작업실','12장 재검수 작업실').replace('수동 후보 우선','재검수 대상만')
 s=s.replace('<div id="metadata"', '<div class="notice" id="recheck-reason" role="note"></div><p class="muted">아래 이전 검수 결과에서 원래 사용자 판정·메모를 확인하세요. 수정은 별도 버전에만 저장됩니다.</p><div id="metadata"',1)
 s=s.replace('<label>클래스<select id="class-filter">','<label>완료 여부<select id="completion-filter"><option value="">전체 12장</option><option value="pending">미완료</option><option value="done">재검수 완료</option></select></label><label>클래스<select id="class-filter">',1)
 s=s.replace('이전 수동 초안','기존 사용자 라벨 (읽기 전용)').replace('현재 초안','이번 수정 초안')
 return s

def handler_for(catalog,store):
 Parent=base.handler_for(catalog,store)
 class Handler(Parent):
  def do_GET(self):
   path=urlsplit(self.path).path
   if path in ['/','/index.html']:return self.send(200,html().encode(),'text/html; charset=utf-8')
   if path=='/app.js':return self.send(200,scripts().encode(),'text/javascript; charset=utf-8')
   if path=='/style.css':return self.send(200,(base.WEB/'style.css').read_bytes()+b'\n#recheck-reason{margin:10px 0;font-size:15px;line-height:1.6}.checks label:first-child{font-weight:700;grid-column:1/-1;}','text/css; charset=utf-8')
   return super().do_GET()
 return Handler

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8767);p.add_argument('--workspace',type=Path,default=DEFAULT);args=p.parse_args()
 cat=initialize(args.workspace);store=Store(args.workspace,cat);server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(cat,store))
 print(f'Recheck12: http://127.0.0.1:{server.server_port}/ | separate workspace {args.workspace}',flush=True)
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:server.server_close()
if __name__=='__main__':main()
