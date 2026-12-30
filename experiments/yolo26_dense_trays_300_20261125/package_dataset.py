"""Export validated labels and the existing real Train/Valid plus approved composites."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import numpy as np
import cv2 as cv
from PIL import Image

from generate import BASE, EVAL, NAMES, OUT, SIZE, PREVIOUS, read, sha, phash, bbox, write

ARCHIVE = OUT / "BAKEVISION_YOLO26n_dense_trays_300_inputs.zip"
W, H = SIZE


def yolo(annotations, width, height):
    lines = []
    for a in annotations:
        cls = a["category_id"]
        x,y,w,h = a["bbox"]
        assert type(cls) is int and 0 <= cls < len(NAMES)
        assert w > 0 and h > 0 and min(x,y) >= -1e-6
        assert x+w <= width+1e-6 and y+h <= height+1e-6
        normalized = ((x+w/2)/width,(y+h/2)/height,w/width,h/height)
        line = f"{cls} "+" ".join(f"{v:.10f}" for v in normalized)
        actual = tuple(map(float,line.split()[1:]))
        assert all(0 <= v <= 1 for v in actual)
        cx,cy,aw,ah = actual
        decoded = ((cx-aw/2)*width,(cy-ah/2)*height,aw*width,ah*height)
        assert max(abs(i-j) for i,j in zip(decoded,(x,y,w,h),strict=True))<1e-5
        lines.append(line)
    assert len(lines)==len(set(lines))
    return "\n".join(lines)+"\n"


def make_labels(rows):
    images, annotations = [], []
    classes=Counter()
    actual_scenes=Counter()
    ratios=[]
    for image_id,row in enumerate(rows,1):
        photo=OUT/"images"/row["image"]
        assert sha(photo)==row["sha256"]
        with Image.open(photo) as im:
            assert im.size==SIZE
            im.verify()
        stem=photo.stem
        with Image.open(OUT/"instance_masks"/f"{stem}.png") as m:
            ids=np.asarray(m)
        assert ids.shape==(H,W)
        objects=row["objects"]
        assert 2<=len(objects)<=8 and set(np.unique(ids))==set(range(len(objects)+1))
        assert not np.any(ids[[0,-1],:]) and not np.any(ids[:,[0,-1]])
        images.append(dict(id=image_id,file_name=f"images/{row['image']}",width=W,height=H,split="train"))
        known=[]
        for obj in objects:
            mask = ids==obj["instance"]
            assert bbox(mask)==obj["bbox"] and int(mask.sum())==obj["visible_pixels"]
            assert 0<=obj["occlusion_fraction"]<=.20
            box=obj["bbox"]
            for ox,oy,ow,oh in known:
                x,y,w,h=box
                intersection=max(0,min(ox+ow,x+w)-max(ox,x))*max(0,min(oy+oh,y+h)-max(oy,y))
                assert intersection/(w*h+ow*oh-intersection)<.85, row["image"]
            known.append(box)
            annotations.append(dict(id=len(annotations)+1,image_id=image_id,category_id=obj["category_id"],
                                    bbox=box,area=obj["visible_pixels"],iscrowd=0,instance=obj["instance"]))
            classes[obj["category_id"]]+=1
        chunk=annotations[-len(objects):]
        (OUT/"labels"/f"{stem}.txt").write_text(yolo(chunk,W,H),encoding="ascii")
        actual_scenes["croissant_at_least_two"] += sum(o["category_id"]==1 for o in objects)>=2
        actual_scenes["repeated_product"] += len(set(o["category_id"] for o in objects))<len(objects)
        actual_scenes["mixed_products"] += len(set(o["category_id"] for o in objects))>1
        ratios.append(max(max(k[2:]) for k in known)/min(max(k[2:]) for k in known))
    actual_scenes["size_ratio_at_least_1_5"] = sum(r>=1.5 for r in ratios)
    write("annotations.coco.json",dict(info={"train_only":True,"bbox":"visible mask envelope, xywh in pixels"},
                    images=images,annotations=annotations,categories=[dict(id=i,name=n) for i,n in enumerate(NAMES)]))
    return classes,actual_scenes


def package():
    rows=read(OUT/"manifest.json")["images"]
    reviews={}
    with (OUT/"visual_review.csv").open(encoding="utf-8",newline="") as f:
        for record in csv.DictReader(f):
            assert record["image"] not in reviews
            reviews[record["image"]]=record
    assert len(rows)==300 and set(reviews)=={r["image"] for r in rows}
    approved=[r for r in rows if reviews[r["image"]]["status"]=="approved"]
    assert len(approved)>=200
    assert all(r["status"] in {"approved","excluded"} for r in reviews.values())
    (OUT/"labels").mkdir(exist_ok=False)
    classes, scenes=make_labels(approved)
    record_manifest=read(BASE/"manifest.json")["real"]
    by_file={r["image"]:r for r in record_manifest}
    checked_out=[BASE/r["image"] for r in record_manifest if r["split"]!="train"]
    independent=[EVAL/r["path"] for r in read(EVAL/"evaluation_manifest.json")["samples"]]
    fingerprints=[]
    forbidden=set()
    for image in checked_out+independent:
        digest=sha(image)
        with Image.open(image) as im:
            fingerprints.append(phash(im))
        forbidden.add(digest)
    for asset in read(OUT/"source_assets.json")["bread_assets"].values():
        assert asset["source_sha256"] not in forbidden
    true_splits=Counter()
    true_objects=Counter()
    real_train_groups=set()
    real_eval_groups={r["group"] for r in record_manifest if r["split"]!="train"}
    reports={}
    archived=set()
    with ZipFile(ARCHIVE,"x",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for split,dest,expected in (("train","train",1179),("valid","val",257)):
            real_coco=read(BASE/f"{split}.coco.json")
            assert {c["id"]:c["name"] for c in real_coco["categories"]}==dict(enumerate(NAMES))
            items=[r for r in real_coco["images"] if r["origin"]=="real_single"]
            labels=defaultdict(list)
            for a in real_coco["annotations"]:
                labels[a["image_id"]].append(a)
            assert len(items)==expected and len({r["id"] for r in items})==expected
            with (OUT/f"{dest}_real_provenance.csv").open("x",encoding="utf-8",newline="") as f:
                w=csv.writer(f);w.writerow(("file","sha256","group","source_train_valid_test"))
                for r in items:
                    row=by_file[r["file_name"]]
                    image=BASE/r["file_name"]
                    digest=sha(image)
                    assert row["split"]==split and digest==row["sha256"] and digest not in archived
                    assert len(labels[r["id"]])==1
                    assert labels[r["id"]][0]["category_id"]==row["cls"]
                    with Image.open(image) as im:
                        assert im.size==(r["width"],r["height"])
                        im.verify()
                    if split=="train":
                        assert digest not in forbidden and row["group"] not in real_eval_groups
                        real_train_groups.add(row["group"])
                    z.write(image,f"{dest}/images/{image.name}",compress_type=ZIP_STORED)
                    entry=yolo(labels[r["id"]],r["width"],r["height"])
                    z.writestr(f"{dest}/labels/{image.stem}.txt",entry)
                    archived.add(digest)
                    w.writerow((image.name,digest,row["group"],split))
                    true_splits[dest]+=1
                    true_objects[dest]+=1
        for r in approved:
            photo=OUT/"images"/r["image"]
            assert r["sha256"] not in archived and r["sha256"] not in forbidden
            with Image.open(photo) as im:
                fingerprint=phash(im)
            assert all((fingerprint^f).bit_count()>5 for f in fingerprints), photo.name
            fingerprints.append(fingerprint)
            assert all(o["source_group"] in real_train_groups and o["source_group"] not in real_eval_groups for o in r["objects"])
            z.write(photo,f"train/images/{photo.name}",compress_type=ZIP_STORED)
            z.write(OUT/"labels"/f"{photo.stem}.txt",f"train/labels/{photo.stem}.txt")
            archived.add(r["sha256"])
            true_splits["train"]+=1
            true_objects["train"]+=len(r["objects"])
        z.write(PREVIOUS/"data.yaml","data.yaml")
        for rel in ("source_assets.json","visual_review.csv",
                    "train_real_provenance.csv","val_real_provenance.csv",
                    "attribution/README.dataset.txt","attribution/README.roboflow.txt"):
            z.write(OUT/rel,rel)
        manifest = read(OUT/"manifest.json")
        manifest["images"] = [dict(r, image=f"train/images/{r['image']}") for r in approved]
        z.writestr("manifest.json",json.dumps(manifest,indent=2))
        coco = read(OUT/"annotations.coco.json")
        for r in coco["images"]:
            r["file_name"] = "train/"+r["file_name"]
        z.writestr("annotations.coco.json",json.dumps(coco,indent=2))
        reports=dict(images=dict(true_splits),objects=dict(true_objects),synthetic_approved=len(approved),
                     synthetic_excluded=len(rows)-len(approved),synthetic_class_counts={NAMES[c]:classes[c] for c in range(8)},
                     trays_by_count=dict(sorted(Counter(len(r["objects"]) for r in approved).items())),
                     target_pairs={f"{pair}_{mode}":count for (pair,mode),count in Counter(
                                      (r["pair"],r["mode"]) for r in approved).items()},
                     other_scene_counts=dict(scenes),heldout_originals=len(checked_out),independent_images=len(independent),
                     model_sha256=sha(Path("models/yolo26n_best.pt")),test_included=False,
                     visibility_range=[min(1-o["occlusion_fraction"] for r in approved for o in r["objects"]),1],
                     placement_prior_images_scanned=read(OUT/"manifest.json")["prior_images_scanned"])
        z.writestr("preflight.json",json.dumps(reports,indent=2))
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        names=z.namelist()
        assert len(names)==len(set(names))
        for split,count in true_splits.items():
            images={Path(n).stem for n in names if n.startswith(split+"/images/")}
            labels={Path(n).stem for n in names if n.startswith(split+"/labels/")}
            assert len(images)==count and images==labels
    reports["zip_sha256"]=sha(ARCHIVE)
    reports["zip_bytes"]=ARCHIVE.stat().st_size
    write("preflight.json",reports)
    print(json.dumps(reports,indent=2))


if __name__=="__main__":
    cv.setNumThreads(1)
    package()

