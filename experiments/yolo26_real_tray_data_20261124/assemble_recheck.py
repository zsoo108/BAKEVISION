import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image,ImageDraw
from index_recheck import fingerprint

experiment=Path(__file__).resolve().parent
project=Path.cwd()
previous=experiment/'reviewed_dataset'
review_dir=experiment/'hold_recheck'
out=experiment/'reviewed_dataset_v2'
earlier=project/'experiments/bplusplus_real_training_20261123'
key='e97e27695c8cfb5d'
license_url='https://creativecommons.org/licenses/by/2.0/'

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

coco=load(previous/'annotations.coco.json')
selection=load(previous/'selection.json')
sources={r['id']:r for r in load(earlier/'source_records.json')['records']}
record=sources[key]
meta=record['metadata']
assert meta['License']==license_url and meta['Author']=='PentaxLimited'
html=(review_dir/'pentax.html').read_text(encoding='utf-8')
assert f'"license": "{license_url}"' in html and f'"acquireLicensePage": "{meta["OriginalLandingURL"]}"' in html
assert meta['Rotation']=='0.0'
comparison=load(review_dir/'fingerprint_index.json')
rows=comparison['rows']
assert any(Path(p).stem=='27111a7799d70394' for p,_,_ in rows)
assert len(rows)>=8989
duplicate_report={}
accepted_file=earlier/'originals'/f'{key}.jpg'
checks={key:accepted_file}
checks.update({r['id']:review_dir/f'{r["id"]}_download.jpg' for r in load(review_dir/'alternative_source_results.json') if r.get('media_http')==200})
for candidate,path in checks.items():
    sha,dh=fingerprint(path)
    rel=path.relative_to(project.parent).as_posix()
    distances=[]
    matches=[]
    for indexed,index_sha,index_dh in rows:
        if index_sha is None or indexed==rel:
            continue
        distance=min((a^b).bit_count() for a in dh for b in index_dh)
        distances.append(distance)
        if sha==index_sha or distance<=6:
            matches.append({'file':indexed,'exact':sha==index_sha,'distance':distance})
    duplicate_report[candidate]={'sha256':sha,'similar_or_exact':matches,'nearest_dhash':min(distances)}
assert record['sha256']==duplicate_report[key]['sha256']
assert not duplicate_report[key]['similar_or_exact'], duplicate_report[key]
w,h=record['size']
with Image.open(accepted_file) as photo:
    assert photo.size==(w,h)
    overlay=photo.convert('RGB')
draw=ImageDraw.Draw(overlay)
image_id=max(r['id'] for r in coco['images'])+1
coco['images'].append({'id':image_id,'file_name':f'images/train/{key}.jpg','width':w,'height':h,'license':1,
    'author':meta['Author'],'flickr_url':meta['OriginalLandingURL'],'session_group':'pentaxlimited','sha256':record['sha256']})
labels=[]
annotation_id=max(a['id'] for a in coco['annotations'])+1
box_set=set()
assert len(record['boxes'])==4
for i,b in enumerate(record['boxes']):
    assert b['LabelName']=='/m/015wgc' and b['IsGroupOf']==b['IsDepiction']=='0'
    x1,y1,x2,y2=(float(b[k]) for k in ('XMin','YMin','XMax','YMax'))
    assert 0<=x1<x2<=1 and 0<=y1<y2<=1 and (x1,y1,x2,y2) not in box_set
    box_set.add((x1,y1,x2,y2))
    width,height=(x2-x1)*w,(y2-y1)*h
    coco['annotations'].append({'id':annotation_id+i,'image_id':image_id,'category_id':1,
        'bbox':[x1*w,y1*h,width,height],'area':width*height,'iscrowd':0,
        'occluded':b['IsOccluded']=='1','truncated':b['IsTruncated']=='1'})
    labels.append('1 '+' '.join(f'{n:.9f}' for n in ((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1)))
    color=['#42e9fc','#ffed64','#a8ff72','#ff69bd'][i]
    draw.rectangle((x1*w,y1*h,x2*w,y2*h),outline=color,width=5)
    draw.text((x1*w+8,y1*h+5),f'{i+1} croissant',fill='white',stroke_fill='black',stroke_width=2)

assert not out.exists()
shutil.copytree(previous,out)
shutil.copy2(accepted_file,out/'images/train'/f'{key}.jpg')
(out/'labels/train'/f'{key}.txt').write_text('\n'.join(labels)+'\n',encoding='ascii')
overlay.thumbnail((640,485))
overlay.save(out/'overlays'/f'{key}.jpg',quality=93)
reasons={
'ee2687b634bb8fbe': 'Unmapped mixed pastry display. Source croissant boxes include other pastries.',
'56f159fade645f65': 'Pain au chocolat is visible beside truncated or occluded baked goods.',
'9163c97a3049a1f5': 'Multiple visually distinct and unmapped pastries in display.',
'9920c75fd705b2e2': 'Original mini-croissant title, but glazed roll style remains ambiguous for this SKU.',
'7c1c3a5a55bb8ae5': 'Filled croissant sandwiches do not match the plain SKU.',
'b945da29d0aa107a': 'Almond and chocolate pastries are mixed with plain ones.',
'c9ab8b0ba0537bdf': 'Outer-edge item and background pastries cannot be resolved.',
'0902c27d391e4898': 'Right rear portion cannot be separated confidently into a fourth item or the end of an existing item.',
'2b654d1eb49272c2': 'Four visible items, but original Flickr license page returned HTTP 404; Open Images metadata alone is insufficient.',
'85ec9925d7891e25': 'Unmapped spiral pastries are in the same plate.',
'e97e27695c8cfb5d': 'Four individual plain croissants confirmed by inspecting layer continuity and box overlay. Middle visible region belongs to the front item. Flickr structured license confirmed.',
'5abba1adff0c6056': 'Spiral and nut-topped pastries are visible with plain croissants.',
}
with (previous/'review.csv').open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f)
    fields=reader.fieldnames+['review_pass_2','license_evidence','origin']
    review=list(reader)
for r in review:
    r['review_pass_2']=reasons.get(r['image_id'],'')
    r['origin']='previous_source_pool'
    if r['image_id']==key:
        r.update(status='train_candidate',reason=reasons[key],confirmed_target_count=4,
            artifact_file=f'images/train/{key}.jpg',session_group='pentaxlimited',sha256=record['sha256'],
            occluded_count=2,license_evidence='Flickr ImageObject license and acquireLicensePage matched HTTP 200')
new_sources=load(review_dir/'alternative_source_results.json')
screen_status={'eden':('hold','Unsupported pains au chocolat and indistinguishable occluded objects.'),'choo':('exclude','Only one croissant.')}
for r in new_sources:
    if r['id'] not in screen_status: continue
    status,reason=screen_status[r['id']]
    review.append({'image_id':r['id'],'status':status,'reason':reason,'size':r['size'],'author':r['author'],
        'original_url':r['page'],'license':r['license_url'],'sha256':duplicate_report[r['id']]['sha256'],
        'license_evidence':r['license_page'],'origin':'new_download_for_review'})
    shutil.copy2(review_dir/f'{r["id"]}_visual.jpg',out/'overlays'/f'{r["id"]}_{status}_preview.jpg')
with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    writer.writerows(review)
with (out/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
    cols=['image_id','status','author','original_url','license','license_evidence','session_group','origin']
    writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(review)
for image in coco['images']:
    path=out/image['file_name']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==image['sha256']
    anns=[ann for ann in coco['annotations'] if ann['image_id']==image['id']]
    text=(out/'labels/train'/f'{path.stem}.txt').read_text().splitlines()
    assert len(anns)==len(text)
    for ann,line in zip(anns,text):
        cls,cx,cy,bw,bh=map(float,line.split())
        w,h=image['width'],image['height']
        x,y,aw,ah=ann['bbox']
        assert cls==ann['category_id']==1 and 0<=x<x+aw<=w+1e-8 and 0<=y<y+ah<=h+1e-8
        assert max(abs(a-b) for a,b in zip(ann['bbox'],[(cx-bw/2)*w,(cy-bh/2)*h,bw*w,bh*h]))<0.001
assert {i['id'] for i in coco['categories']}==set(range(8))
assert len(set(a['id'] for a in coco['annotations']))==len(coco['annotations'])
assert len(coco['images'])==3 and len(coco['annotations'])==10
dump(out/'annotations.coco.json',coco)
selection['ids']={k:[r['image_id'] for r in review if r['status']==k] for k in ['train_candidate','hold','exclude']}
selection['counts']={k:len(v) for k,v in selection['ids'].items()}
selection['object_counts_by_id']={'1':10}
selection['status_scope']='Previous 21-image Open Images pool and two newly obtained screening photos'
dump(out/'selection.json',selection)
dump(out/'duplicate_check_v2.json',{'roots':comparison['roots'],'readable':sum(sha is not None for _,sha,_ in rows),
    'unreadable':[p for p,sha,_ in rows if sha is None],'review_matches':duplicate_report,
    'threshold':6,'independent_eval_id_observed':True,'note':'Original source path ignored for the previously downloaded promoted image.'})
dump(out/'acquisition_status_v2.json',{'roboflow_universe_http':403,'roboflow_api_http':401,
    'newly_downloaded':2,'newly_downloaded_accepted':0,'previous_hold_promoted':1,'alternative_sources':new_sources})
(out/'README.md').write_text(
    '# BAKEVISION YOLO26n real tray candidates v2\n\n'
    'Train candidates only. Three photos, ten croissant instances (class 1), all three with contact/occlusion. '
    'Two candidates from v1 are preserved byte-for-byte; one previously held photo was promoted. '
    'All photos originate from Flickr and are CC BY 2.0. Source annotations by Google Open Images are CC BY 4.0. '
    'Attribution, review results and class IDs are recorded in the CSV and JSON files.\n\n'
    'Viewing derivatives in overlays were resized and annotated. The newly retrieved Flickr photos for screening '
    'include mixed unmapped pastries and a single croissant, so neither is in the train folder. '
    'Keep unsupported or ambiguous items out of the training set; omitting their labels in a partly labelled frame '
    'would train the detector to treat them as background. The independent evaluation split was preserved. '
    'Hashes cannot resolve all different views from the same physical capture session. No training performed.\n',encoding='utf-8')
archive=experiment/'BAKEVISION_YOLO26n_real_tray_candidates_v2.zip'
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(out.rglob('*')):
        if path.is_file(): z.write(path,path.relative_to(out).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print('zip',len(z.namelist()),archive.stat().st_size)
print('selection',selection['counts'],'indexed',len(rows),'matches',duplicate_report)

