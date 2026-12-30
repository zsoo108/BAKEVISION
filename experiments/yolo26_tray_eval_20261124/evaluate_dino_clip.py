import hashlib,json,sys
from pathlib import Path
from statistics import median
from time import perf_counter
from PIL import Image,ImageOps
import torch
import transformers
sys.path.insert(0,str(Path.cwd()))
from backend.services.dino_clip import CONFIG, CLASS_ALIASES, LocalRunner, photo_clip_configuration
sys.path.insert(0,"experiments/yolo26_real_comparison")
from compare_real import EVAL, MANIFEST_SHA, metrics, sha
def main(out):
 torch.set_num_threads(4)
 manifest=EVAL/"evaluation_manifest.json"
 assert sha(manifest)==MANIFEST_SHA
 samples=json.loads(manifest.read_text(encoding="utf-8"))["samples"]
 prompts, classes=photo_clip_configuration()
 assert sorted(classes.values())==list(range(20))
 for name,idx in classes.items():
  if idx<8:
   from compare_real import NAMES
   assert name==NAMES[idx]
 paths=[Path("models/dino-clip/dino"),Path("models/dino-clip/clip")]
 model=LocalRunner(*paths,clip_prompt_sets=prompts)
 results=[]
 for r in samples:
  path=EVAL/r["path"]
  assert sha(path)==r["sha256"]
  with Image.open(path) as f: image=ImageOps.exif_transpose(f).convert("RGB")
  assert list(image.size)==r["size"]
  model(image)
  times=[]
  for _ in range(3):
   start=perf_counter()
   predictions=model(image)
   times.append((perf_counter()-start)*1000)
  rows=[]
  for box, score, top, second in predictions:
   name, probability=top
   cid=classes[CLASS_ALIASES.get(name,name)]
   rows.append(dict(box=box, class_id=cid, score=score, clip_score=probability, clip_margin=probability-second[1],
                    clip_second=second[0]))
  results.append(dict(image_id=r["image_id"],elapsed_ms_median=median(times),elapsed_ms_trials=times,
       stage_counts=model.stage_counts,**metrics(rows,r["objects"],r["ignore_objects"]),raw_predictions=rows))
 with out.open("x",encoding="utf-8") as f:
  json.dump(dict(model="dino-clip",evaluation_manifest_sha256=MANIFEST_SHA,device="cpu",threads=4,
       versions=dict(torch=torch.__version__,transformers=transformers.__version__),
       checkpoint_sha256={str(p):sha(p) for p in [paths[0]/"model.safetensors",paths[1]/"pytorch_model.bin"]},
       class_map=classes,native_filter={k:CONFIG[k] for k in ("box_threshold","text_threshold","nms_iou","max_area_ratio","min_relative_area")},
       full_sku_evaluation=False,samples=results),f,indent=2,allow_nan=False)
 print(json.dumps(results))
main(Path(sys.argv[1]))

