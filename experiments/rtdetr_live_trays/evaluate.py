"""Run B and B+ on the same independent, manually labeled webcam trays."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys
from time import perf_counter

from collect import NAMES, oriented_image, read, records, save


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"rtdetr_colab_ab"))
from run_ab import area, intersection, iou, match, model_and_processor

import torch

PROJECT = HERE.parents[1]
B = PROJECT/"artifacts/rtdetr_ab_final_analysis_20261120/extracted/rtdetr_real_synthetic/best_epoch_15"
BPLUS = HERE/"checkpoints"/"best_epoch_04"
FILES = ("model.safetensors","config.json","preprocessor_config.json")
THRESHOLD = .25


def diagnostics(predictions, gt):
    covers = [[j for j,g in enumerate(gt) if intersection(p["box"],g["box"])/area(g["box"]) >= .5]
              for p in predictions]
    merged = [i for i,targets in enumerate(covers) if len(targets) >= 2]
    # A merged region cannot count as a correctly localized individual object.
    individual = [(i,p) for i,p in enumerate(predictions) if i not in merged]
    positions = match([p for _,p in individual],gt,False)
    hits = {individual[i][0]:j for i,j in positions.items()}
    supported_hits = [(i,j) for i,j in hits.items() if gt[j]["class"] is not None]
    correct = sum(predictions[i]["class"]==gt[j]["class"] for i,j in supported_hits)
    pairs = [[i+1,j+1] for i,p in enumerate(predictions) for j,q in enumerate(predictions)
             if j>i and iou(p["box"],q["box"]) >= .90]
    extras = [i+1 for i,targets in enumerate(covers) if targets and all(gt[j]["class"] is None for j in targets)]
    unknown = sorted(set(extras) | {i+1 for i,j in hits.items() if gt[j]["class"] is None})
    mixed = [i+1 for i in merged if any(gt[j]["class"] is None for j in covers[i])
             and any(gt[j]["class"] is not None for j in covers[i])]
    actual = Counter(g["name"] for g in gt)
    predicted = Counter(NAMES[p["class"]] for p in predictions)
    return dict(
        location_matches=len(hits), objects=len(gt), supported_localized=len(supported_hits),
        supported_objects=sum(g["class"] is not None for g in gt), correctly_classified=correct,
        actual=dict(actual), predicted=dict(predicted), full_tray_exact=actual==predicted,
        supported_count_exact=all(actual[name]==predicted[name] for name in NAMES),
        count_error={name:predicted[name]-actual[name] for name in (*NAMES, *(actual.keys()-set(NAMES)))},
        croissant_3_exact=(predicted["croissant"]==3 if actual["croissant"]==3 else None),
        merged_boxes=[dict(prediction=i+1,truth=[j+1 for j in covers[i]]) for i in merged],
        duplicate_pairs=pairs, unsupported_billing_candidates=unknown,
        mixed_supported_unsupported_boxes=mixed,
    )


def load_trays(ids):
    paths = {p.parent.name:p for p in records()}
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate tray ID in frozen evaluation list.")
    loaded = []
    for identifier in ids:
        if identifier not in paths:
            raise ValueError(f"Tray ID is not registered in the independent workspace: {identifier}")
        path = paths[identifier]
        row = read(path)
        annotation = path.with_name("labels.json")
        if not annotation.is_file():
            raise ValueError(f"No saved annotation: {identifier}")
        label = read(annotation)
        if label["tray_id"] != identifier or label["complete"] is not True:
            raise ValueError(f"Incomplete annotation: {identifier}")
        linked = {p["id"] for p in row["near_duplicates"]}
        if linked.intersection(ids):
            raise ValueError(f"Only one frame from a flagged similar pair: {identifier}")
        original = path.with_name(row["file"])
        if hashlib.sha256(original.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError(f"Changed original: {identifier}")
        image,_ = oriented_image(original)
        width,height = image.size
        for obj in label["objects"]:
            cls, name = obj["class"], obj["name"]
            x,y,x2,y2 = obj["box"]
            if not (all(map(math.isfinite,obj["box"])) and 0<=x<x2<=width and 0<=y<y2<=height
                    and ((cls is None and bool(name.strip()) and name not in NAMES)
                         or (type(cls) is int and 0<=cls<8 and NAMES[cls]==name))):
                raise ValueError(f"Invalid annotation: {identifier}")
        loaded.append((row,label,image))
    return loaded


@torch.inference_mode()
def predict(model,processor,image,device):
    if device.type=="cuda":
        torch.cuda.synchronize()
    start=perf_counter()
    encoded=processor(images=image,return_tensors="pt").to(device)
    response=processor.post_process_object_detection(model(**encoded),threshold=THRESHOLD,
                                                      target_sizes=[(image.height,image.width)])[0]
    output=[]
    for box,score,cls in zip(response["boxes"].tolist(),response["scores"].tolist(),response["labels"].tolist(),strict=True):
        clipped=[min(max(0,v), image.width if i%2==0 else image.height) for i,v in enumerate(box)]
        if area(clipped)>0:
            output.append(dict(box=clipped,score=score,**{"class":cls}))
    if device.type=="cuda":
        torch.cuda.synchronize()
    return output,(perf_counter()-start)*1000


def summarize(rows):
    total=lambda key:sum(r[key] for r in rows)
    count=len(rows)
    threes=[r["croissant_3_exact"] for r in rows if r["croissant_3_exact"] is not None]
    return dict(trays=count,location_recall=total("location_matches")/max(1,total("objects")),
                supported_class_accuracy=(total("correctly_classified")/total("supported_localized")
                                          if total("supported_localized") else None),
                supported_detection_recall=total("correctly_classified")/max(1,total("supported_objects")),
                full_tray_exact_rate=total("full_tray_exact")/count,
                supported_count_exact_rate=total("supported_count_exact")/count,
                product_count_mae={name:sum(abs(r["count_error"].get(name,0)) for r in rows)/count
                                   for name in sorted({name for r in rows for name in r["count_error"]})},
                merged_boxes=sum(len(r["merged_boxes"]) for r in rows),
                duplicate_pairs=sum(len(r["duplicate_pairs"]) for r in rows),
                unsupported_billing_candidates=sum(len(r["unsupported_billing_candidates"]) for r in rows),
                mixed_supported_unsupported_boxes=sum(len(r["mixed_supported_unsupported_boxes"]) for r in rows),
                croissant_3=dict(exact=sum(threes),total=len(threes)),mean_ms=total("milliseconds")/count)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--b",type=Path,default=B)
    cli.add_argument("--bplus",type=Path,default=BPLUS)
    cli.add_argument("--trays",type=Path,help="Text file with one confirmed tray ID per line.")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=cli.parse_args()
    processors={}
    for name,path in (("B",args.b),("B+",args.bplus)):
        missing=[str(path/file) for file in FILES if not (path/file).is_file()]
        if missing:
            print(f"{name} missing: " + ", ".join(missing),file=sys.stderr)
            continue
        processors[name]=read(path/"preprocessor_config.json")
        if processors[name].get("size")!={"height":640,"width":640}:
            raise ValueError(f"{name} requires a 640 x 640 processor.")
        print(f"{name} checkpoint files present: {path}")
    if len(processors)!=2:
        raise SystemExit(2)
    if processors["B"]!=processors["B+"]:
        raise ValueError("Processor configurations differ. Do not compare these checkpoints.")
    if not records():
        print("No registered real tray images. No inference or evaluation JSON was produced.")
        return
    if not args.trays or not args.output:
        cli.error("Provide --trays and --output.")
    if args.output.exists():
        raise FileExistsError(args.output)
    ids=[line.strip() for line in args.trays.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not ids:
        print("No tray IDs selected. No inference or evaluation JSON was produced.")
        return
    trays=load_trays(ids)
    device=torch.device(args.device)
    if device.type=="cpu":
        torch.set_num_threads(min(4,torch.get_num_threads()))
    outputs={}
    for name,path in (("B",args.b),("B+",args.bplus)):
        model,processor=model_and_processor(path,False)
        model.eval().to(device)
        predict(model,processor,trays[0][2],device)  # Untimed in summaries
        rows=[]
        for row,label,image in trays:
            predictions,ms=predict(model,processor,image,device)
            rows.append(dict(tray_id=row["id"],session=row["session"],milliseconds=ms,
                             predictions=predictions,**diagnostics(predictions,label["objects"])))
        outputs[name]=dict(checkpoint=str(path.resolve()),summary=summarize(rows),trays=rows)
        del model,processor
    save(args.output,dict(device=str(device),threshold=THRESHOLD,input_size=[640,640],
                          matching_iou=.5,duplicate_iou=.9,additional_nms=False,models=outputs))
    print(args.output)


if __name__=="__main__":
    main()
