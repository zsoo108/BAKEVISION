"""Export and independently validate YOLO and COCO against the rendered instance masks."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT=Path("experiments/synthetic_tray_train_200")
WIDTH,HEIGHT=720,540


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def write(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")


def export(accepted):
    manifest=read("composition_manifest.json")
    catalog=read("catalog.json")
    assert len(manifest["images"])==200
    anns, shown, image_rows = [], [], []
    class_objects=Counter()
    class_images=Counter()
    groups=defaultdict(set)
    mask_refs=defaultdict(list)
    row_status=[]
    for index,row in enumerate(manifest["images"],1):
        path=Path(row["image"])
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==row["sha256"]
        with Image.open(ROOT/path) as im:
            assert im.size==(WIDTH,HEIGHT)
            overlay=im.convert("RGB")
        mask=np.asarray(Image.open(ROOT/row["mask"]))
        assert mask.shape==(HEIGHT,WIDTH) and mask.dtype==np.uint8
        assert set(np.unique(mask))==set(range(len(row["objects"])+1))
        assert 3<=len(row["objects"])<=8
        image_rows.append(dict(id=index,file_name=path.as_posix(),width=WIDTH,height=HEIGHT))
        loc_labels=[]
        count=Counter()
        draw=ImageDraw.Draw(overlay)
        for obj in row["objects"]:
            isa=obj["instance"]
            cls=obj["category_id"]
            assert 0<=cls<7 and count.total()<8
            yy,xx=np.nonzero(mask==isa)
            x,y=int(xx.min()),int(yy.min())
            w,h=int(xx.max())+1-x,int(yy.max())+1-y
            assert [x,y,w,h]==obj["bbox"]
            assert len(xx)==obj["visible_pixels"] and obj["occlusion_fraction"]<=.16
            assert 0<=x<x+w<=WIDTH and 0<=y<y+h<=HEIGHT
            anns.append(dict(id=len(anns)+1,image_id=index,category_id=cls,bbox=[x,y,w,h],area=w*h,
                             iscrowd=0,visible_instance_id=isa))
            txt=f"{cls} {(x+w/2)/WIDTH:.10f} {(y+h/2)/HEIGHT:.10f} {w/WIDTH:.10f} {h/HEIGHT:.10f}"
            k,cx,cy,bw,bh=map(float,txt.split())
            reconstructed=[(cx-bw/2)*WIDTH,(cy-bh/2)*HEIGHT,bw*WIDTH,bh*HEIGHT]
            assert k==cls and all(abs(a-b)<1e-5 for a,b in zip(reconstructed,obj["bbox"],strict=True))
            loc_labels.append(txt)
            draw.rectangle((x,y,x+w-1,y+h-1),outline="#54ff9e",width=2)
            draw.text((x+3,y+3),f"{isa}:{cls}",fill="white",stroke_width=2,stroke_fill="black")
            count[cls]+=1
            groups[obj["source_group"]].add(path.name)
            mask_refs[obj["asset_id"]].append(path.name)
        label_path=ROOT/"labels"/path.with_suffix(".txt").name
        label_path.write_text("\n".join(loc_labels)+"\n",encoding="ascii")
        assert label_path.read_text().splitlines()==loc_labels
        assert len(set(loc_labels))==len(loc_labels)==len(row["objects"])
        class_images.update(count.keys())
        class_objects.update(count)
        row_status.append(dict(image=path.as_posix(),objects=len(loc_labels),counts=json.dumps(dict(count)),
                               contact_mode=row["layout"],status="train_candidate" if accepted else "pending_visual_review"))
        overlay.thumbnail((177,132),Image.Resampling.LANCZOS)
        shown.append((overlay,path.stem,row["layout"]))
    for k in range(10):
        grid=Image.new("RGB",(900,620),"#e9e9e9")
        for j,(tile,stem,mode) in enumerate(shown[20*k:20*k+20]):
            x,y=j%5*180,j//5*155
            grid.paste(tile,(x,y))
            ImageDraw.Draw(grid).text((x+2,y+132),f"{stem} {mode}",fill="black")
        grid.save(ROOT/"review"/f"trays_{k+1:02d}.jpg",quality=91)
    categories=[dict(id=c["id"],name=c["name"],supercategory="bread") for c in catalog]
    output=ROOT/"annotations.coco.json"
    write(output.name,dict(info=dict(description="Synthetic train-only candidates",visual_review_complete=accepted),
                           images=image_rows,annotations=anns,categories=categories))
    disk=read(output.name)
    assert disk["annotations"]==anns and len(disk["images"])==200 and len({a["id"] for a in anns})==len(anns)
    write("related_samples.json",dict(source_groups={k:sorted(v) for k,v in groups.items()},reused_masks=mask_refs,
                                     split_rule="Keep the entire synthetic collection in train."))
    with (ROOT/"image_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(row_status[0]))
        writer.writeheader()
        writer.writerows(row_status)
    counts=[dict(**c,images=class_images[c["id"]],objects=class_objects[c["id"]]) for c in catalog]
    write("summary.json",dict(images=200,objects=len(anns),format_validation_passed=200,
                             train_candidates=200 if accepted else 0,under_review=0 if accepted else 200,excluded=0,
                             source_groups=len(groups),source_masks=len(mask_refs),classes=counts,
                             objects_per_tray=dict(Counter(r["objects"] for r in row_status)),
                             layout_counts=dict(Counter(r["layout"] for r in manifest["images"])),
                             contact_or_overlap_croissant_pair=sum(r["touching_croissant_pair"] for r in manifest["images"])))
    print("200 valid image/mask/YOLO/COCO records", len(anns))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accept-visual-review",action="store_true")
    export(parser.parse_args().accept_visual_review)

