"""Offline crop refinement on the frozen real tray, using only local checkpoints."""
import json, math, os, runpy, sys
from pathlib import Path
from statistics import median
from time import perf_counter
from PIL import Image, ImageOps
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import torch
import transformers
root=Path.cwd()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from backend.services.dino_clip import CONFIG, CLASS_ALIASES, LocalRunner, photo_clip_configuration
m=runpy.run_path("experiments/yolo26_real_comparison/compare_real.py")
sha, inter, area, iou, metrics=[m[k] for k in ("sha","inter","area","iou","metrics")]
prior=root/"experiments/yolo26_tray_eval_20261124/dino_clip.json"
paired=root/"experiments/yolo26_real_finetune_pilot/final_eval_20261124"
old=json.loads(prior.read_text())
for p,h in old["checkpoint_sha256"].items(): assert sha(root/p)==h
manifest=m["EVAL"]/"evaluation_manifest.json"
assert sha(manifest)==old["evaluation_manifest_sha256"]==m["MANIFEST_SHA"]
truth,=json.loads(manifest.read_text(encoding="utf-8"))["samples"]
photo=m["EVAL"]/truth["path"]
assert sha(photo)==truth["sha256"]
with Image.open(photo) as f: image=ImageOps.exif_transpose(f).convert("RGB")
W,H=image.size
assert [W,H]==truth["size"]
prompts, classes=photo_clip_configuration()
assert classes==old["class_map"] and all(classes[name]==i for i,name in enumerate(m["NAMES"]))
assert {k:CONFIG[k] for k in old["native_filter"]}==old["native_filter"]
variants={"full":{"image":image,"crop":[0,0,W,H]}}
yolo={}
for name in ("baseline","pilot"):
 info=json.loads((paired/f"{name}.json").read_text())
 assert sha(manifest)==info["evaluation_manifest_sha256"]
 model,h=next(iter(info["checkpoint_sha256"].items()))
 assert sha(root/"models"/model)==h
 sample,=info["samples"]
 assert sample["image_id"]==truth["image_id"]
 yolo[name]=sample
 seed=max(range(len(sample["raw_predictions"])),key=lambda i:area(sample["raw_predictions"][i]["box"]))
 box=sample["raw_predictions"][seed]["box"]
 x1,y1,x2,y2=box
 px,py=.05*(x2-x1),.05*(y2-y1)
 crop=[max(0,math.floor(x1-px)),max(0,math.floor(y1-py)),min(W,math.ceil(x2+px)),min(H,math.ceil(y2+py))]
 variants[name]={"image":image.crop(crop),"crop":crop,"seed_index":seed}
 variants[name]["image"].save(out/f"crop_{name}.png")

def rows(preds,crop,im):
 results=[]
 for box,score,top,second in preds:
  clipped=[max(0.,min(float(v),im.width if i%2==0 else im.height)) for i,v in enumerate(box)]
  assert area(clipped)>0
  translated=[v+crop[i%2] for i,v in enumerate(clipped)]
  assert 0<=translated[0]<translated[2]<=W and 0<=translated[1]<translated[3]<=H
  results.append(dict(box=translated,crop_box=clipped,class_id=classes[CLASS_ALIASES.get(top[0],top[0])],
                      score=float(score),clip_score=float(top[1]),clip_second=second[0],
                      clip_margin=float(top[1]-second[1]),origin="dino"))
 return results

# Replace only when two corroborating, spatially distinct same-class detections
# are predominantly inside the seed. Ground truth is not used to route or fuse.
def fuse(variant, original, candidates):
 start=perf_counter()
 idx=variant["seed_index"]
 seed=original[idx]
 box=seed["box"]
 evidence=[]
 for item in sorted(candidates,key=lambda x:x["score"],reverse=True):
  pixels=area(item["box"])
  if (item["class_id"] != seed["class_id"] or pixels > .65*area(box)
      or inter(item["box"],box)/pixels < .75 or any(iou(item["box"],x["box"])>=.4 for x in evidence)):
   continue
  evidence.append(item)
 if len(evidence)<2:
  return original, {"replacement":False,"evidence":len(evidence),"merge_ms":(perf_counter()-start)*1000}
 output=list(evidence)
 removed=[]
 for i,item in enumerate(original):
  if i==idx: continue
  if any(item["class_id"]==p["class_id"] and (iou(item["box"],p["box"])>=.5
       or inter(item["box"],p["box"])/min(area(item["box"]),area(p["box"]))>=.8) for p in evidence):
   removed.append(i)
  else:
   output.append(item)
 return output,{"replacement":True,"evidence":len(evidence),"duplicates_removed":removed,
                "merge_ms":(perf_counter()-start)*1000}

def evaluate(pred):
 result=metrics(pred,truth["objects"],truth["ignore_objects"])
 result["false_positives_excluding_ignore"]=len(pred)-len(result["ignored_overlap_indices"])-result["class_correct"]
 result["nonmerged_outside_ignore_mismatch"]=result["false_positives_excluding_ignore"]-result["merged_boxes"]
 return {**result,"raw_predictions":pred}

torch.set_num_threads(4)
print("runtime",torch.__version__,transformers.__version__,"crops",[(k,v["crop"]) for k,v in variants.items()],flush=True)
paths=[root/"models/dino-clip"/n for n in ("dino","clip")]
runner=LocalRunner(*paths,clip_prompt_sets=prompts)
for name,v in variants.items():
 runner(v["image"])
 print("warmup",name,flush=True)
 times=[]; predictions=None
 for repeat in range(3):
  start=perf_counter()
  native=runner(v["image"])
  times.append((perf_counter()-start)*1000)
  current=rows(native,v["crop"],v["image"])
  if predictions is not None:
   assert predictions==current
  predictions=current
  print("sample",name,repeat,round(times[-1]),len(predictions),flush=True)
 v.update(predictions=predictions,dino_ms_trials=times,dino_ms=median(times),stage_counts=runner.stage_counts.copy())
historic=old["samples"][0]
results={"B_full":{**evaluate(variants["full"]["predictions"]),"ms":variants["full"]["dino_ms"]}}
for name,s in yolo.items():
 original=[dict(p,origin="yolo") for p in s["raw_predictions"]]
 results[f"A_{name}"]={**evaluate(original),"ms":s["elapsed_ms_median"]}
 v=variants[name]
 refined, fusion=fuse(v,original,v["predictions"])
 results[f"C_{name}"]={**evaluate(refined),**fusion,
  "ms":v["dino_ms"]+s["elapsed_ms_median"]+fusion["merge_ms"],"time_type":"sum of stage medians + fusion"}
payload=dict(truth=truth,settings=dict(device="cpu",threads=4,dino_torch=torch.__version__,
            transformers=transformers.__version__,dino_filter=old["native_filter"],class_map=classes,
            yolo="saved outputs, imgsz=640 conf=0.25 iou=0.7 and CPU 4 threads",dino_repeats=3,padding=.05),
 old_full_ms=historic["elapsed_ms_median"],old_full_metrics={k:historic[k] for k in ("location_matches","class_correct","merged_boxes")},
 crops={k:{x:y for x,y in v.items() if x!="image"} for k,v in variants.items()},results=results)
with (out/"results.json").open("x",encoding="utf-8") as f: json.dump(payload,f,indent=2,allow_nan=False)
print([(k,p["class_correct"],p["merged_boxes"],p["ms"]) for k,p in results.items()],flush=True)

