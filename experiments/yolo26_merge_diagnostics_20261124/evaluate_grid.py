"""Compare the existing YOLO26n detection heads on the frozen photo and training-synthetic trays."""
from collections import Counter
import csv
import itertools
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/"yolo26_real_comparison"))
from compare_real import EVAL, MANIFEST_SHA, NAMES, area, inter, iou, metrics, sha

SYNTH = OUT.parent/"synthetic_tray_train_200"
CHECKPOINT = ROOT/"models/yolo26n_best.pt"
EXPECTED_SHA = "2a796b4fba91e458d7ee1705afbfe91e9c229641ec2449ef532a2204807bcbb2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(name, data):
    with (OUT/name).open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def load_data():
    manifest = EVAL/"evaluation_manifest.json"
    assert sha(manifest)==MANIFEST_SHA and len(read(manifest)["samples"])==1
    real = read(manifest)["samples"][0]
    source = EVAL/real["path"]
    assert sha(source)==real["sha256"] and [o["class_id"] for o in real["objects"]]==[1]*3
    with Image.open(source) as file:
        rgb = ImageOps.exif_transpose(file).convert("RGB")
    assert list(rgb.size)==real["size"]
    frozen = dict(id=real["image_id"],image=rgb,truth=real["objects"],ignored=real["ignore_objects"])

    reviewed = SYNTH/"image_review.csv"
    with reviewed.open(encoding="utf-8-sig", newline="") as file:
        approved = {r["image"] for r in csv.DictReader(file) if r["status"]=="train_candidate"}
    annotated = read(SYNTH/"annotations.coco.json")
    assert annotated["info"]["visual_review_complete"]
    coco = {r["file_name"]:r for r in annotated["images"]}
    lookup = {}
    for a in annotated["annotations"]:
        x,y,w,h = a["bbox"]
        assert w>0 and h>0
        lookup.setdefault(a["image_id"], []).append(dict(class_id=a["category_id"], xyxy=[x,y,x+w,y+h]))
    sampled = []
    for r in read(SYNTH/"composition_manifest.json")["images"]:
        if not r["touching_croissant_pair"]:
            continue
        name=r["image"]
        assert name in approved and r["layout"] in ("contact","overlap")
        assert sha(SYNTH/name)==r["sha256"]
        with Image.open(SYNTH/name) as file:
            rgb=file.convert("RGB")
        expected=lookup[coco[name]["id"]]
        assert Counter((o["category_id"],tuple(o["bbox"])) for o in r["objects"]) == Counter(
            (a["class_id"],(x,y,x2-x,y2-y)) for a in expected for x,y,x2,y2 in [a["xyxy"]])
        assert sum(o["class_id"]==1 for o in expected)>=2
        assert all(0<=x<x2<=rgb.width and 0<=y<y2<=rgb.height
                   for a in expected for x,y,x2,y2 in [a["xyxy"]])
        sampled.append(dict(id=name,image=rgb,truth=expected,ignored=[],layout=r["layout"],
                            probe_truth_indices=[0,1]))
        assert [r["objects"][i]["category_id"] for i in (0,1)]==[1,1]
    assert len(sampled)==68
    return frozen, sampled


def match_positions(pred, truth, merged, same_class=False):
    ranked=sorted(((iou(p["box"], t["xyxy"]),i,j) for i,p in enumerate(pred)
                   if i not in merged for j,t in enumerate(truth)
                   if not same_class or p["class_id"]==t["class_id"]),reverse=True)
    picked,seen={},set()
    for value,i,j in ranked:
        if value<.5:
            break
        if i not in picked and j not in seen:
            picked[i]=j
            seen.add(j)
    return picked


def score(pred, sample, times):
    truth=sample["truth"]
    q=metrics(pred, truth, sample["ignored"])
    match = match_positions(pred,truth,set(q["merged_indices"]))
    crop_pos = sum(truth[j]["class_id"]==1 for j in match.values())
    crop_correct = {j for i,j in match.items() if truth[j]["class_id"]==pred[i]["class_id"]==1}
    # Manifest uses the first placed pair; COCO preserves that order.
    target=set(sample.get("probe_truth_indices",range(3)))
    q.update(id=sample["id"],layout=sample.get("layout","real"),
             croissant_location_matches=crop_pos,croissant_correct=len(crop_correct),
             croissant_pair_correct=len(target & crop_correct),
             croissant_pair_both_correct=target<=crop_correct,
             locations=[dict(prediction=i,truth=j,iou=iou(pred[i]["box"],truth[j]["xyxy"])) for i,j in match.items()],
             elapsed_ms=statistics.median(times),timing_trials_ms=times,predicted_boxes=pred)
    return q


def output_rows(result):
    boxes = result.boxes
    return [dict(box=xy,class_id=c,score=s)
            for xy,c,s in zip(boxes.xyxy.tolist(),boxes.cls.int().tolist(),boxes.conf.tolist(),strict=True)
            if area(xy)>0]


def evaluate(model, sample, args, trials):
    times=[]
    for _ in range(trials):
        start=perf_counter()
        result=model.predict(sample["image"],**args)[0]
        times.append((perf_counter()-start)*1000)
    return score(output_rows(result),sample,times)


def summarize(rows):
    add=lambda k:sum(r[k] for r in rows)
    count=lambda r:r["product_count"]["croissant"]
    correct=lambda r:r["croissant_correct"]==count(r)["truth"]
    return dict(images=len(rows),predictions=add("predictions"),truth=add("ground_truth"),
                location=add("location_matches"),class_correct=add("class_correct"),
                croissant_truth=sum(count(r)["truth"] for r in rows),
                croissant_pred=sum(count(r)["scoped"] for r in rows),
                croissant_location=add("croissant_location_matches"),croissant_correct=add("croissant_correct"),
                croissant_mae=sum(abs(count(r)["scoped_error"]) for r in rows)/len(rows),
                croissant_count_exact=sum(count(r)["scoped_error"]==0 for r in rows),
                all_croissants_correct=sum(correct(r) for r in rows),
                touching_pair_both_correct=sum(r["croissant_pair_both_correct"] for r in rows),
                merged=add("merged_boxes"),duplicates=add("duplicate_pairs"),
                elapsed_ms=statistics.median(r["elapsed_ms"] for r in rows))


def observe_pre_nms(model, real, args, nms):
    import torch
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    captured = {}
    def observe(module, inputs, output):
        tensor=output[0] if isinstance(output,(tuple,list)) else output
        captured["head"]=tensor.detach().cpu()
        captured["shape"]=tuple(inputs[0].shape[-2:])

    h=model.predictor.model.register_forward_hook(observe)
    try:
        model.predict(real["image"],**args)
    finally:
        h.remove()
    head=captured["head"]
    if nms:
        assert head.ndim==3 and head.shape[1]==12, tuple(head.shape)
        flat=head[0].T
        xy=xywh2xyxy(flat[:,:4])
        sc=flat[:,4:]
    else:
        assert head.ndim==3 and head.shape[-1]==6, tuple(head.shape)
        flat=head[0]
        xy=flat[:,:4].clone()
        sc=torch.zeros((len(flat),len(NAMES)), dtype=flat.dtype)
        sc.scatter_(1,flat[:,5:6].long(),flat[:,4:5])
    xy=scale_boxes(captured["shape"],xy,(real["image"].height,real["image"].width))
    boxlist=xy.tolist()
    peak,top=[],[]
    truth=real["truth"]
    for gt in truth:
        choices=[]
        for j,b in enumerate(boxlist):
            if area(b)<=0: continue
            this_iou=iou(b,gt["xyxy"])
            if this_iou<.5: continue
            if sum(inter(b,g["xyxy"])/area(g["xyxy"])>=.5 for g in truth)>=2: continue
            value,cid=sc[j].max(0)
            choices.append(dict(box=b,iou=this_iou,max_score=float(value),class_id=int(cid),
                                croissant_score=float(sc[j,1])))
        peak.append(dict(candidates_at_iou50=len(choices),
                         best_any_class=max(choices,key=lambda x:x["max_score"],default=None),
                         best_croissant=max(choices,key=lambda x:x["croissant_score"],default=None)))
    for j,b in enumerate(boxlist):
        value,cid=sc[j].max(0)
        if value>=.05 and area(b)>0:
            top.append(dict(box=b,score=float(value),class_id=int(cid)))
    return dict(shape=list(head.shape), tensor_kind="decoded_before_nms" if nms else "one_to_one_topk_before_conf",
                candidates_above_005=top, best_per_truth=peak)


def main():
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    settings.update({"sync":False})
    torch.set_num_threads(4)
    assert sha(CHECKPOINT)==EXPECTED_SHA
    real,synth=load_data()
    summaries=[]
    for nms,size in itertools.product((True,False),(640,960)):
        # A new wrapper per head and size avoids reusing a predictor fused for the other head.
        model=YOLO(str(CHECKPOINT),task="detect")
        assert model.names==dict(enumerate(NAMES))
        kwargs=dict(nms=nms,imgsz=size,conf=.05,iou=.7,device="cpu",verbose=False)
        for conf in (.25,.05):
            kwargs["conf"]=conf
            model.predict(real["image"],**kwargs)
            assert bool(model.predictor.model.end2end)==(not nms)
            real_row=evaluate(model,real,kwargs,5)
            rows=[evaluate(model,r,kwargs,1) for r in synth]
            label=f'{"nms" if nms else "nmsfree"}_{size}_{int(conf*100):02d}'
            write(label+".json",dict(real=real_row,synthetic=rows))
            row=dict(setting=label,nms=nms,input_size=size,conf=conf,
                     real=summarize([real_row]),synthetic=summarize(rows))
            summaries.append(row)
            print(json.dumps(row),flush=True)
        write(f'raw_{"nms" if nms else "nmsfree"}_{size}.json',observe_pre_nms(model,real,kwargs,nms))
    assert sha(CHECKPOINT)==EXPECTED_SHA
    write("summary.json",dict(checkpoint_sha=EXPECTED_SHA,ultralytics=ultralytics.__version__,torch=torch.__version__,
          synthetic_seen_during_training=True,real_manifest_sha=MANIFEST_SHA,rows=summaries))


if __name__=="__main__":
    os.environ.setdefault("YOLO_AUTOINSTALL","false")
    with TemporaryDirectory(prefix="bakevision-diagnosis-") as config:
        os.environ["YOLO_CONFIG_DIR"]=config
        main()

