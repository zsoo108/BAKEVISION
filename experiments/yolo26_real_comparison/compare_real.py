"""Evaluate a bakery checkpoint against the frozen public real-tray manifest."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
EVAL = PROJECT / "experiments/bplusplus_public_eval"
NAMES = ("bagel", "croissant", "custardcreambread", "pizzabread",
         "redbeanbread", "saltbread", "soboro", "whitebread")
MANIFEST_SHA = "22b22df5d23014bf6b3a0ed1c1e52c6357fee8cbc08f1b30ab0d04552501532f"
CONFIDENCE = .25
REPEATS = 3


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inter(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def area(b):
    return (b[2]-b[0]) * (b[3]-b[1])


def iou(a, b):
    overlap = inter(a, b)
    return overlap / (area(a)+area(b)-overlap)


def metrics(pred, truth, ignored):
    merged = [i for i,p in enumerate(pred)
              if sum(inter(p["box"], g["xyxy"])/area(g["xyxy"]) >= .5 for g in truth) >= 2]
    pairs = sorted(((iou(p["box"],g["xyxy"]),i,j) for i,p in enumerate(pred)
                    if i not in merged for j,g in enumerate(truth)),reverse=True)
    matched, used = {}, set()
    for score,i,j in pairs:
        if score < .5:
            break
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    dup = [[i,j] for i,p in enumerate(pred) for j,q in enumerate(pred) if j>i and iou(p["box"],q["box"]) >= .9]
    overlaps_ignore = [i for i,p in enumerate(pred) if i not in matched and i not in merged and
                       any(iou(p["box"],r["xyxy"])>=.5 or inter(p["box"],r["xyxy"])/area(p["box"])>=.5
                           for r in ignored)]
    ignore_indices = set(overlaps_ignore)
    gt_count = Counter(g["class_id"] for g in truth)
    raw_count = Counter(p["class_id"] for p in pred)
    scoped_count = Counter(p["class_id"] for i,p in enumerate(pred) if i not in ignore_indices)
    correct = sum(pred[i]["class_id"] == truth[j]["class_id"] for i,j in matched.items())
    ids = sorted(gt_count)
    return dict(ground_truth=len(truth), predictions=len(pred), location_matches=len(matched), class_correct=correct,
                class_accuracy_given_location=correct/len(matched) if matched else None,
                class_correct_out_of_truth=correct/len(truth), merged_boxes=len(merged),
                duplicate_pairs=len(dup), merged_indices=merged, duplicate_indices=dup,
                ignored_overlap_indices=overlaps_ignore,
                product_count={NAMES[i]:dict(truth=gt_count[i],raw=raw_count[i],scoped=scoped_count[i],
                                             raw_error=raw_count[i]-gt_count[i],
                                             scoped_error=scoped_count[i]-gt_count[i]) for i in ids})


def load_engine(engine, weights):
    import torch

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.set_num_threads(4)
    version = {"torch": torch.__version__}
    if engine == "bplus":
        import transformers
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

        model = RTDetrForObjectDetection.from_pretrained(
            weights, local_files_only=True, use_safetensors=True, disable_custom_kernels=True).eval()
        processor = RTDetrImageProcessor.from_pretrained(weights, local_files_only=True)
        if model.config.id2label != dict(enumerate(NAMES)) or processor.size != {"height":640,"width":640}:
            raise ValueError("Unexpected RT-DETR class map or input size")
        version["transformers"] = transformers.__version__

        @torch.inference_mode()
        def predict(im):
            encoded = processor(images=im, return_tensors="pt")
            out = processor.post_process_object_detection(model(**encoded), threshold=CONFIDENCE,
                                                          target_sizes=[(im.height,im.width)])[0]
            return out["boxes"].tolist(),out["labels"].tolist(),out["scores"].tolist()
    else:
        import ultralytics
        from ultralytics import YOLO, settings

        settings.update({'sync': False})

        model = YOLO(str(weights))
        if model.names != dict(enumerate(NAMES)):
            raise ValueError("Unexpected YOLO class map")
        version["ultralytics"] = ultralytics.__version__

        def predict(im):
            out = model.predict(im, imgsz=640, conf=CONFIDENCE, iou=.7, device="cpu", verbose=False)[0].boxes
            return out.xyxy.tolist(), out.cls.int().tolist(), out.conf.tolist()
    return predict, version


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("yolo11","yolo26","bplus"), required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.engine=="bplus":
        weights=args.weights.resolve(strict=True)
        reference=json.loads((EVAL/"b_vs_bplus_27111/frozen_settings.json").read_text(encoding="utf-8"))
        checkpoint={name:sha(weights/name) for name in reference["checkpoint_sha256"]["B+"]}
        if checkpoint!=reference["checkpoint_sha256"]["B+"]:
            raise ValueError("B+ hashes changed")
    else:
        weights=args.weights.resolve(strict=True)
        if not weights.is_file() or weights.suffix!=".pt":
            raise ValueError("Specify the existing local trained best.pt")
        checkpoint={weights.name:sha(weights)}
    manifest=EVAL/"evaluation_manifest.json"
    if sha(manifest)!=MANIFEST_SHA:
        raise ValueError("Test manifest changed")
    samples=json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    predict,versions=load_engine(args.engine,weights)
    result=[]
    for r in samples:
        path=EVAL/r["path"]
        if sha(path)!=r["sha256"]:
            raise ValueError(f"Image hash mismatch {path}")
        with Image.open(path) as f:
            rgb=ImageOps.exif_transpose(f).convert("RGB")
        if list(rgb.size)!=r["size"]:
            raise ValueError("Image dimensions mismatch")
        predict(rgb)
        times=[]
        for _ in range(REPEATS):
            start=perf_counter()
            raw,classes,scores=predict(rgb)
            times.append((perf_counter()-start)*1000)
        rows=[]
        for box,cls,score in zip(raw,classes,scores,strict=True):
            clipped=[min(max(0,v),rgb.width if i%2==0 else rgb.height) for i,v in enumerate(box)]
            if area(clipped)>0:
                rows.append(dict(box=clipped,class_id=cls,score=score))
        result.append(dict(image_id=r["image_id"], elapsed_ms_median=median(times), elapsed_ms_trials=times,
                           **metrics(rows,r["objects"],r["ignore_objects"]), raw_predictions=rows))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(model=args.engine,checkpoint=str(weights),checkpoint_sha256=checkpoint, versions=versions,
                 evaluation_manifest_sha256=MANIFEST_SHA, device="cpu", threads=4, confidence=CONFIDENCE,
                 input_target=640,matching_iou=.5,duplicate_iou=.9,merge_truth_coverage=.5,repeats=REPEATS,
                 full_sku_evaluation=False,samples=result)
    with args.output.open("x",encoding="utf-8") as handle:
        json.dump(payload,handle,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    with TemporaryDirectory(prefix='bakevision-eval-') as config:
        os.environ['YOLO_CONFIG_DIR'] = config
        main()


