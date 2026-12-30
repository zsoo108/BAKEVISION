from pathlib import Path
import json,csv,hashlib,collections,sys
from functools import lru_cache
@lru_cache(None)
def file_digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
R=Path.cwd();O=R/'tools/tray_labeler';sys.path.insert(0,str(O));import server as m
idx=json.loads((R/'artifacts/yolo_readiness_20261117_v1/existing_index.json').read_text());old=json.loads((R/'data/bread20_review_workspace/reviews.json').read_text());new=json.loads((R/'data/bread20_recheck_v1/reviews.json').read_text());cat=json.loads((R/'data/bread20_review_workspace/catalog_snapshot.json').read_text());rows=[];counts=collections.Counter();multi=0;photo_multi=0
for e in cat['samples']:
 v=new['reviews'].get(e['id'],old['reviews'].get(e['id'],{}));boxes=v.get('boxes',e['initial_boxes']);classes=sorted({b['class_id'] for b in boxes});p=R/e['image_path'];data=p.read_bytes()
 from PIL import Image
 with Image.open(p) as im:h=m.dhash(im)
 exact=[x['path'] for x in idx if x['sha256']==m.sha(data)];near=[x['path'] for x in idx if (x['dhash']^h).bit_count()<=4]
 if len(boxes)>1:multi+=1
 for b in boxes:counts[b['class_id']]+=1
 rows.append({'id':e['id'],'source_set':'canonical53','image_path':e['image_path'],'image_kind':'existing_public_photo_candidate','arrangement':'multi_box_single_class_candidate' if len(boxes)>1 else 'single_box_candidate','annotation_objects':len(boxes),'annotation_classes':classes,'user_status':v.get('status','unreviewed'),'user_completed':v.get('checks',{}).get('recheck_done',False),'training_approved':False,'sha256':m.sha(data),'exact_old_dataset_matches':len(exact),'near_old_dataset_candidates':len(near),'source_url':e['source_url'],'license':e['license']})
preview=json.loads((R/'data/tray_dataset_review/20261116_roboflow/public_sample_manifest.json').read_text());visual=json.loads((R/'data/tray_dataset_review/20261116_roboflow/visual_review.json').read_text())['samples']
for e in preview:
 v=visual[e['sample_id']];p=R/e['image_path'];assert p.is_file();n=v['visible_bread_count'];photo_multi+=n>1
 rows.append({'id':e['sample_id'],'source_set':'roboflow_public_preview','image_path':e['image_path'],'image_kind':'real_photo_thumbnail_unapproved','arrangement':'different_shapes_unverified_classes' if n>1 else 'single_bread_preview','annotation_objects':None,'annotation_classes':[],'user_status':'hold','user_completed':False,'training_approved':False,'sha256':file_digest(p),'exact_old_dataset_matches':sum(x['sha256']==file_digest(p) for x in idx),'near_old_dataset_candidates':None,'source_url':e['source_url'],'license':e['license']})
external=R/'artifacts/yolo_readiness_20261117_v1/external_samples'
for p in external.glob('*.jpg'):
 e=json.loads(p.with_suffix('.source.json').read_text());rows.append({'id':p.stem,'source_set':'openimages_prior_samples','image_path':p.relative_to(R).as_posix(),'image_kind':'real_photo_unapproved','arrangement':'multiple_baked_products_class_mapping_uncertain','annotation_objects':len(e['source_boxes']),'annotation_classes':'SOURCE taxonomy,not BAKEVISION IDs','user_status':'hold_or_exclusion_recommended','user_completed':False,'training_approved':False,'sha256':file_digest(p),'exact_old_dataset_matches':sum(x['sha256']==file_digest(p) for x in idx),'near_old_dataset_candidates':None,'source_url':e.get('image_url','see .source.json'),'license':'OpenImages image CC BY2.0 / annotation CC BY4.0; see source metadata'})
p=R/'test_bread.jpg'
if p.exists():rows.append({'id':'existing_test_bread_collage','source_set':'root_test_image','image_path':'test_bread.jpg','image_kind':'existing_four_tile_collage_NOT_real_tray','arrangement':'synthetic_collage','annotation_objects':None,'annotation_classes':[],'user_status':'not_for_real_tray_ground_truth','user_completed':False,'training_approved':False,'sha256':file_digest(p),'exact_old_dataset_matches':sum(x['sha256']==file_digest(p) for x in idx),'near_old_dataset_candidates':None,'source_url':'existing project artifact','license':'derived sources require provenance review'})
with (O/'existing_photo_inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary={'old_single_label_images':len(idx),'old_multibox_label_images':sum(len(e['boxes'])>1 for e in idx),'canonical_53_images':53,'canonical_53_multi_box_candidates':multi,'canonical_53_registered_multiclass_label_images':sum(isinstance(e['annotation_classes'],list) and len(e['annotation_classes'])>1 for e in rows if e['source_set']=='canonical53'),'canonical_53_source_photo_exact_old_duplicates':sum(e['exact_old_dataset_matches']>0 for e in rows if e['source_set']=='canonical53'),'canonical_53_near_old_candidates':sum(bool(e['near_old_dataset_candidates']) for e in rows if e['source_set']=='canonical53'),'public_preview_images':len(preview),'public_mixed_shape_preview_candidates':photo_multi,'public_preview_source_label_pairs':0,'prior_openimages_samples':len(list(external.glob('*.jpg'))),'known_collages':int(p.exists()),'approved_registered_mixed_tray_gt_images':0,'user_recheck_revision':new['revision'],'new_training_images_created':0,'real_user_photos_acquired_this_task':0,'source_object_counts_not_final_ground_truth':dict(counts)}
(O/'inventory_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
managed_cat_path=m.DEFAULT/'catalog_snapshot.json';managed_review_path=m.DEFAULT/'reviews.json'
managed_cat=json.loads(managed_cat_path.read_text()) if managed_cat_path.exists() else {'samples':[]}
managed_reviews=json.loads(managed_review_path.read_text())['reviews'] if managed_review_path.exists() else {}
classes=json.loads((R/'data/bread20_preparation/classes.json').read_text())['classes'];current=[]
for c in classes:
 cid=c['class_id'];current.append({'class_id':cid,'name':c['name'],'old_single_object_images':sum(any(b[0]==cid for b in e['boxes']) for e in idx),'old_53_all_status_annotation_objects':counts[cid],'current_registered_real_mixed_train_images':sum(row['split']=='train' and row['scene_type']=='mixed' and any(b['class_id']==cid for b in managed_reviews.get(row['id'],{}).get('boxes',[])) for row in managed_cat['samples']),'current_independent_test_images':sum(row['split']=='test' and any(b['class_id']==cid for b in managed_reviews.get(row['id'],{}).get('boxes',[])) for row in managed_cat['samples']),'current_independent_test_objects':sum(sum(b['class_id']==cid for b in managed_reviews.get(row['id'],{}).get('boxes',[])) for row in managed_cat['samples'] if row['split']=='test'),'status':'real_tray_data_needed'})
with (O/'registered_class_coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=current[0]);w.writeheader();w.writerows(current)
