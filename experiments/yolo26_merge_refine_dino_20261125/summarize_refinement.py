from pathlib import Path
import json, runpy, zipfile, csv
root=Path(__file__).resolve().parent
doc=json.loads((root/'results.json').read_text())
m=runpy.run_path('experiments/yolo26_real_comparison/compare_real.py')
truth=doc['truth']
results=doc['results']
names={v:k for k,v in doc['settings']['class_map'].items()}
audit=[]
for key, v in doc['crops'].items():
 raw=v['predictions']
 scores=m['metrics'](raw,truth['objects'],truth['ignore_objects'])
 audit.append(dict(method=key,crop_xyxy=v['crop'],pixel_area_pct=100*m['area'](v['crop'])/(truth['size'][0]*truth['size'][1]),
           raw_location_matches=scores['location_matches'],raw_class_correct=scores['class_correct'],
           raw_dino_predictions=len(raw),dino_ms=v['dino_ms'],classes=[names[r['class_id']] for r in raw]))
(root/'crop_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(audit)
for key,r in results.items():
 print(key,'LOCATION',r['location_matches'],'SKU',r['class_correct'],'COUNT',r['product_count']['croissant'],
       'MERGED',r['merged_boxes'],'DUP',r['duplicate_pairs'],'FP',r['false_positives_excluding_ignore'],
       'nonmerge',r['nonmerged_outside_ignore_mismatch'],'ignore',len(r['ignored_overlap_indices']),
       'MS',r['ms'],'EVIDENCE',r.get('evidence'))

