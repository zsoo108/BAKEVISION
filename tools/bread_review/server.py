"""Loopback-only review server. Original images/labels and POS are read-only."""
import argparse
import hashlib
import io
import json
import math
import mimetypes
import os
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).resolve().parent
SOURCE = ROOT/'data/bread20_samples/20261116_finalreview_v2/reviewed_manifest.json'
DATASET = 'bread53-v2-20261116'
STATES = {'unreviewed', 'fit', 'hold', 'exclude'}
CHECKS = ['image_seen', 'labels_seen', 'class_correct', 'objects_complete', 'rights_checked', 'scene_checked']


def now():
    return datetime.now(timezone.utc).isoformat()


def read_boxes(path):
    if not path:
        return []
    result=[]
    for line in (ROOT/path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            c,x,y,w,h=map(float,line.split())
            result.append({'class_id':int(c),'x':x,'y':y,'w':w,'h':h})
    return result


def load_catalog():
    rows=json.loads(SOURCE.read_text(encoding='utf-8'))
    classes=json.loads((ROOT/'data/bread20_preparation/classes.json').read_text(encoding='utf-8'))['classes']
    seeds=json.loads((WEB/'seed_drafts.json').read_text(encoding='utf-8'))['samples']
    catalog=[]
    for r in rows:
        sid=r['sample_id']; path=(ROOT/r['image_path']).resolve()
        assert path.is_relative_to(ROOT/'data/bread20_samples') and path.is_file()
        original=read_boxes(r.get('bbox_label_path'))
        prior=read_boxes(r.get('draft_label_path'))
        starter=[]
        if sid in seeds:
            seed=seeds[sid];pw,ph=seed['preview_size']
            for c,x1,y1,x2,y2 in seed['boxes']:
                starter.append({'class_id':c,'x':(x1+x2)/2/pw,'y':(y1+y2)/2/ph,'w':(x2-x1)/pw,'h':(y2-y1)/ph})
        catalog.append({'id':sid,'class_id':r['target_class_id'],'name':r['target_class'],
            'image_path':r['image_path'].replace('\\','/'),'width':r['width'],'height':r['height'],
            'image_url':'/media/'+sid,'thumbnail_url':'/thumb/'+sid,
            'sha256':r['sha256'],'source_url':r['source_url'],'license':r['license'],
            'license_url':r['license_url'],'author':r['author'],'scene_group':r.get('scene_group',''),
            'prior_review':{'status':r['status_v2'],'note':r['note_v2'],'reviewer':'assistant; not independent human approval'},
            'automated_review':{'decode_ok':r.get('decode_ok'),'sha256_matches':r.get('sha256_matches'),'exif_orientation':r.get('exif_orientation')},
            'priority':r['status_v2'] in ['reviewed_candidate','unlabelled_candidate'],
            'original_boxes':original,'prior_draft_boxes':prior,'starter_boxes':starter,
            'initial_boxes':prior or original or starter,'training_approved':False})
    assert len(catalog)==53 and sum(r['priority'] for r in catalog)==18
    return {'dataset_id':DATASET,'requested_priority_count':21,'actual_priority_count':18,
            'notice':'요청의 후보 21장은 클래스별 합계·기존 기록과 다릅니다. 실제 후보는 18장(3+3+3+1+8)입니다.',
            'classes':classes,'samples':catalog,'training_approved':False}


class Conflict(Exception): pass


class Store:
    def __init__(self,workspace,catalog):
        self.path=workspace.resolve();self.path.mkdir(parents=True,exist_ok=True)
        self.history=self.path/'history';self.history.mkdir(exist_ok=True)
        self.file=self.path/'reviews.json';self.catalog=catalog
        self.ids={s['id'] for s in catalog['samples']};self.lock=threading.RLock()
        self.lookup={s['id']:s for s in catalog['samples']}

    def read(self):
        if self.file.exists():
            value=json.loads(self.file.read_text(encoding='utf-8'))
            if value.get('dataset_id')!=DATASET:raise ValueError('저장 파일의 데이터셋이 다릅니다.')
            return value
        return {'schema_version':1,'dataset_id':DATASET,'revision':0,'reviews':{},'training_approved':False}

    def validate(self,reviews):
        if not isinstance(reviews,dict) or len(reviews)>53:raise ValueError('잘못된 검수 목록')
        clean={}
        for sid,r in reviews.items():
            if sid not in self.ids or not isinstance(r,dict):raise ValueError('알 수 없는 이미지 ID')
            if r.get('status') not in STATES:raise ValueError('잘못된 검수 상태')
            note=r.get('note',''); reviewer=r.get('reviewer','')
            if not isinstance(note,str) or len(note)>6000 or not isinstance(reviewer,str) or len(reviewer)>100:raise ValueError('메모/검수자 형식 오류')
            flags=r.get('checks',{})
            if not isinstance(flags,dict):raise ValueError('확인 항목 형식 오류')
            flags={k:flags.get(k) is True for k in CHECKS}
            if r['status']=='fit' and not flags['image_seen']:raise ValueError('적합 판정 전 이미지 직접 확인을 체크해 주세요.')
            boxes=r.get('boxes',[])
            if not isinstance(boxes,list) or len(boxes)>300:raise ValueError('박스 개수 오류')
            normalized=[]
            for b in boxes:
                if not isinstance(b,dict):raise ValueError('박스 형식 오류')
                c=b.get('class_id')
                if type(c) is not int or not 0<=c<=19:raise ValueError('클래스 ID는 정수 0~19입니다.')
                v=[b.get(k) for k in ['x','y','w','h']]
                if any(type(x) not in [int,float] or not math.isfinite(x) for x in v):raise ValueError('박스는 유한한 숫자여야 합니다.')
                x,y,w,h=v
                if w<=0 or h<=0 or min(x-w/2,y-h/2)<-1e-7 or max(x+w/2,y+h/2)>1+1e-7:raise ValueError('박스가 이미지 범위를 벗어납니다.')
                normalized.append(dict(class_id=c,x=x,y=y,w=w,h=h))
            if r.get('training_approved') is True:raise ValueError('학습 최종 승인은 이 도구에서 허용하지 않습니다.')
            clean[sid]={'status':r['status'],'note':note,'reviewer':reviewer,'checks':flags,
                'boxes':normalized,'label_state':'draft' if normalized else 'unlabelled',
                'reviewed_at':r.get('reviewed_at') if isinstance(r.get('reviewed_at'),str) else None,
                'training_approved':False}
            source=self.lookup[sid]
            clean[sid]['source_record']={k:source[k] for k in ['id','image_path','class_id','name','width','height','sha256','source_url','license','license_url','author','scene_group','prior_review','automated_review']}
        return clean

    def save(self,payload):
        if not isinstance(payload,dict):raise ValueError('JSON 객체가 필요합니다.')
        if payload.get('schema_version',1)!=1:raise ValueError('지원하지 않는 저장 형식입니다.')
        if payload.get('dataset_id')!=DATASET:raise ValueError('데이터셋 ID 불일치')
        clean=self.validate(payload.get('reviews'))
        with self.lock:
            old=self.read()
            if type(payload.get('base_revision')) is not int or payload['base_revision']!=old['revision']:raise Conflict('다른 창에서 저장됐습니다. JSON을 내보내 보관한 뒤 서버에서 다시 불러오세요.')
            stamp=now()
            for sid,r in clean.items():
                # Server timestamp records changes. Imported timestamps are not blindly trusted.
                prior=old['reviews'].get(sid,{})
                meaningful=lambda v:{k:x for k,x in v.items() if k!='reviewed_at'}
                r['reviewed_at']=prior.get('reviewed_at') if meaningful(r)==meaningful(prior) else stamp
            doc={'schema_version':1,'dataset_id':DATASET,'revision':old['revision']+1,
                 'saved_at':stamp,'reviews':clean,'training_approved':False}
            folder=self.history/f'{doc["revision"]:06d}_{uuid.uuid4().hex[:8]}'
            folder.mkdir();(folder/'labels_draft').mkdir()
            # Each transaction is a new immutable snapshot; originals are never writable here.
            (folder/'reviews.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
            for sid,r in clean.items():
                if r['boxes']:
                    (folder/'labels_draft'/f'{sid}.txt').write_text(''.join(f'{b["class_id"]} {b["x"]:.8f} {b["y"]:.8f} {b["w"]:.8f} {b["h"]:.8f}\n' for b in r['boxes']),encoding='utf-8')
            temporary=self.path/f'.reviews-{uuid.uuid4().hex}.tmp'
            with temporary.open('w',encoding='utf-8') as f:
                json.dump(doc,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
            os.replace(temporary,self.file)
            return doc


def handler_for(catalog,store):
    lookup={s['id']:s for s in catalog['samples']}
    thumbnail_cache={}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,code,body,kind='application/json; charset=utf-8'):
            if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode('utf-8')
            self.send_response(code);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=unquote(urlsplit(self.path).path)
            try:
                if path=='/api/catalog':return self.send(200,catalog)
                if path=='/api/reviews':return self.send(200,store.read())
                if path=='/api/export':return self.send(200,dict(store.read(),catalog=catalog))
                if path=='/api/labels.zip':
                    state=store.read();buffer=io.BytesIO()
                    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
                        z.writestr('review_manifest.json',json.dumps(dict(state,catalog=catalog),ensure_ascii=False,indent=2))
                        for sid,r in state['reviews'].items():
                            if r['boxes']:
                                z.writestr(f'labels_draft/{sid}.txt',''.join(f'{b["class_id"]} {b["x"]:.8f} {b["y"]:.8f} {b["w"]:.8f} {b["h"]:.8f}\n' for b in r['boxes']))
                    return self.send(200,buffer.getvalue(),'application/zip')
                if path.startswith(('/media/','/thumb/')):
                    sid=path.split('/')[-1]
                    if sid not in lookup:return self.send(404,{'error':'image not found'})
                    p=ROOT/lookup[sid]['image_path']
                    if path.startswith('/thumb/'):
                        if sid not in thumbnail_cache:
                            with Image.open(p) as im:
                                im=im.convert('RGB');im.thumbnail((420,280));buffer=io.BytesIO();im.save(buffer,'JPEG',quality=82)
                            thumbnail_cache[sid]=buffer.getvalue()
                        return self.send(200,thumbnail_cache[sid],'image/jpeg')
                    return self.send(200,p.read_bytes(),mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
                files={'/':'index.html','/index.html':'index.html','/app.js':'app.js','/style.css':'style.css'}
                if path in files:
                    p=WEB/files[path];return self.send(200,p.read_bytes(),mimetypes.guess_type(p.name)[0]+'; charset=utf-8')
                return self.send(404,{'error':'not found'})
            except Exception as e:self.send(500,{'error':str(e)})
        def do_POST(self):
            if urlsplit(self.path).path!='/api/reviews':return self.send(404,{'error':'not found'})
            expected=f'http://{self.headers.get("Host","")}'
            if self.headers.get('Host') not in [f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}']:return self.send(403,{'error':'loopback host required'})
            if self.headers.get('Origin') not in [None,expected]:return self.send(403,{'error':'cross origin rejected'})
            if not self.headers.get('Content-Type','').startswith('application/json'):return self.send(415,{'error':'JSON required'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=2_000_000:return self.send(413,{'error':'request size invalid'})
                payload=json.loads(self.rfile.read(n));return self.send(200,store.save(payload))
            except Conflict as e:self.send(409,{'error':str(e)})
            except (ValueError,TypeError,KeyError) as e:self.send(422,{'error':str(e)})
            except Exception:self.send(500,{'error':'저장 실패. 기존 파일은 유지됩니다.'})
    return Handler


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765)
    p.add_argument('--workspace',type=Path,default=ROOT/'data/bread20_review_workspace')
    args=p.parse_args();catalog=load_catalog()
    if not args.workspace.resolve().is_relative_to(ROOT/'data/bread20_review_workspace'):raise ValueError('검수 전용 폴더만 사용 가능합니다.')
    store=Store(args.workspace,catalog)
    (store.path/'catalog_snapshot.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf-8')
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(catalog,store))
    print(f'Bread review: http://127.0.0.1:{args.port} | 53 images, 18 priority | Ctrl+C to stop',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
