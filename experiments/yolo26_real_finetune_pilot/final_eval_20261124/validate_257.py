import hashlib,json,os,shutil,tempfile,runpy
from pathlib import Path
from PIL import Image,ImageOps

p=Path.cwd()
out=p/'experiments/yolo26_real_finetune_pilot/final_eval_20261124'
training=p/'datasets/external_candidates/review_20261124/hold_refinement/dataset_v4'
stage=p/'experiments/yolo26_capture_intake/staged_followup_1384'
compare=runpy.run_path(str(p/'experiments/yolo26_real_comparison/compare_real.py'))
config=json.loads((p/'experiments/yolo26_real_finetune_pilot/pilot_config.json').read_text())
checkpoint=['yolo26n_best.pt','yolo26n_real5_best.pt']
with tempfile.TemporaryDirectory(prefix='bakevision-val-') as wd:
 root=Path(wd)
 os.environ['YOLO_CONFIG_DIR']=str(root/'yolo')
 os.environ['YOLO_OFFLINE']='true'
 import torch,ultralytics,yaml
 from ultralytics import YOLO,settings
 settings.update({'sync':False})
 torch.set_num_threads(4)
 shutil.copytree(stage/'val',root/'val')
 data=yaml.safe_load((stage/'data.yaml').read_text(encoding='utf8'))
 data.update(path=root.as_posix(),train='val/images',val='val/images')
 (root/'data.yaml').write_text(yaml.safe_dump(data),encoding='utf8')
 assert len(list((root/'val/images').iterdir()))==config['valid']==257
 truth=json.loads((training/'annotations.coco.json').read_text())
 masks=[r for r in truth['images'] if r['subset']=='multi_instance']
 args=dict(imgsz=640,conf=0.001,iou=0.7,batch=8,device='cpu',workers=0,rect=True,plots=False,verbose=False,half=False,split='val',max_det=300)
 results={}
 for name in checkpoint:
  model=YOLO(str(p/'models'/name),task='detect')
  meta={key:model.ckpt.get(key) for key in ('epoch','train_metrics')}
  train_diagnostics=[]
  for r in masks:
   with Image.open(training/r['file_name']) as f: photo=ImageOps.exif_transpose(f).convert('RGB')
   box=model.predict(photo,device='cpu',imgsz=640,conf=.25,iou=.7,verbose=False)[0].boxes
   prediction=[dict(box=xyxy,class_id=cls,score=score) for xyxy,cls,score in zip(box.xyxy.tolist(),box.cls.int().tolist(),box.conf.tolist(),strict=True)]
   gt=[]
   for a in truth['annotations']:
    if a['image_id']==r['id']:
     x,y,w,h=a['bbox']
     gt.append(dict(class_id=a['category_id'],xyxy=[x,y,x+w,y+h]))
   metrics=compare['metrics'](prediction,gt,[])
   train_diagnostics.append(dict(image=Path(r['file_name']).name,**metrics))
  values=model.val(data=str(root/'data.yaml'),project=str(root/'runs'),name=name,**args)
  per_class={model.names[i]:{'precision':float(values.box.p[j]),'recall':float(values.box.r[j]),'mAP50':float(values.box.ap50[j]),'mAP50-95':float(values.box.ap[j]),'instances':int(values.nt_per_class[i])} for j,i in enumerate(values.ap_class_index.tolist())}
  assert set(per_class)==set(model.names.values())
  results[name]={'checkpoint_training_metrics':meta,'metrics':{k:float(v) for k,v in values.results_dict.items()},'classes':per_class,'training_contact_diagnostics':train_diagnostics}
  print('DONE',name,results[name]['metrics'],flush=True)
  (out/'validation_257.json').write_text(json.dumps({'settings':args,'threads':4,'torch':torch.__version__,'ultralytics':ultralytics.__version__,'results':results},indent=2),encoding='utf-8')

