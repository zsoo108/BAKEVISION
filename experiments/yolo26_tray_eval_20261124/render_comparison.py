"""Render ground truth and frozen comparisons without editing evaluation inputs."""
import csv
import json
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps

OUT = Path(__file__).resolve().parent
EVAL = OUT.parent/"bplusplus_public_eval"
MODELS = [("yolo11","YOLO11"),("yolo26","YOLO26n"),("bplus","RT-DETR B+"),("dino_clip","DINO + CLIP")]
FONT = Path("C:/Windows/Fonts/arial.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/arialbd.ttf")
catalog = json.loads(Path("data/bread20_preparation/classes.json").read_text(encoding="utf-8-sig"))["classes"]
names = {r["class_id"]:r["name"] for r in catalog}


def main():
    truth = json.loads((EVAL/"evaluation_manifest.json").read_text(encoding="utf8"))["samples"][0]
    with Image.open(EVAL/truth["path"]) as source:
        original=ImageOps.exif_transpose(source).convert("RGB")
    items={}
    for key,label in MODELS:
        file = OUT / (f"{key}_serial.json" if key != "dino_clip" else "dino_clip.json")
        d=json.loads(file.read_text(encoding="utf8"))
        sample=d["samples"][0]
        assert sample["image_id"]==truth["image_id"]
        items[label]=sample

    thumb_w,thumb_h=500,375
    tw,th=526,449
    canvas=Image.new("RGB",(tw*2,th*3+72),"#f3f5f8")
    draw=ImageDraw.Draw(canvas)
    title=ImageFont.truetype(str(FONT_BOLD),26)
    label_font=ImageFont.truetype(str(FONT_BOLD),15)
    body=ImageFont.truetype(str(FONT),16)
    draw.text((16,10),"BAKEVISION / Real tray object detection",font=title,fill="#182737")
    draw.text((16,43),"Open Images 27111a7799d70394  |  Andrew Malone, CC BY 2.0",font=body,fill="#344b60")

    def panel(index,title_text,lines):
        x=index%2*tw+13
        y=index//2*th+73
        draw.text((x,y),title_text,font=title,fill="#182737")
        for j,line in enumerate(lines):
            draw.text((x,y+410+19*j),line,font=body,fill="#344b60")
        frame=original.resize((thumb_w,thumb_h),Image.Resampling.LANCZOS)
        return x,y,frame,ImageDraw.Draw(frame)

    def box(draw,xy,text,color,position="top"):
        x,y,x2,y2=[round(v*(thumb_w/original.width if i%2==0 else thumb_h/original.height)) for i,v in enumerate(xy)]
        draw.rectangle((x,y,min(thumb_w-1,x2),min(thumb_h-1,y2)),outline=color,width=3)
        w=round(draw.textlength(text,font=label_font))+10
        u=max(0,min(x,thumb_w-w))
        v=max(0,min(y2-21 if position=="bottom" else y,thumb_h-21))
        draw.rectangle((u,v,u+w,v+20),fill=color)
        draw.text((u+5,v+1),text,font=label_font,fill="#142033")

    x,y,frame,fd=panel(0,"Ground truth",["3 labeled croissants; the unknown pastry is an ignore region."])
    for i,g in enumerate(truth["objects"],1):
        box(fd,g["xyxy"],f"Croissant {i}","#88eeb0")
    for g in truth["ignore_objects"]:
        box(fd,g["xyxy"],"Unknown pastry","#d3d9df")
    canvas.paste(frame,(x,y+30))
    for idx,(title_text,s) in enumerate(items.items(),1):
        x,y,frame,fd=panel(idx,title_text,[f'Individual {s["location_matches"]}/3  |  Correct label {s["class_correct"]}/3  |  Merged {s["merged_boxes"]}',
                        f'Croissant count: {s["product_count"]["croissant"]["raw"]}/3  |  CPU median {s["elapsed_ms_median"]:.1f} ms'])
        for i,p in enumerate(s["raw_predictions"]):
            merged=i in s["merged_indices"]
            color="#ffbd88" if merged else ("#d3d9df" if i in s["ignored_overlap_indices"] else "#82d6ff")
            text=f'{names[p["class_id"]]}  {p["score"]:.2f}'+("  merged" if merged else "")
            box(fd,p["box"],text,color,position="bottom" if i%2 else "top")
        canvas.paste(frame,(x,y+30))
    x,y=tw+13,2*th+73
    draw.text((x,y),"Box key",font=title,fill="#182737")
    for j,(color,legend) in enumerate([("#88eeb0","Ground truth"),("#d3d9df","Unknown pastry or prediction in its ignore region"),
                                      ("#82d6ff","Prediction"),("#ffbd88","Merged prediction")]):
        draw.rectangle((x,y+48+29*j,x+15,y+63+29*j),fill=color)
        draw.text((x+23,y+46+29*j),legend,font=body,fill="#182737")
    draw.text((x,y+184),"Labels show native detector scores.",font=body,fill="#344b60")
    draw.text((x,y+209),"Private model evaluation of a single public photo.",font=body,fill="#344b60")
    canvas.save(OUT/"model_comparison.jpg",quality=93)

    rows=[]
    for label,s in items.items():
        row={"model":label}
        row.update({k:s[k] for k in ("ground_truth","predictions","location_matches","class_correct","merged_boxes",
                                    "duplicate_pairs","elapsed_ms_median")})
        row["croissant_raw"]=s["product_count"]["croissant"]["raw"]
        row["croissant_raw_error"]=s["product_count"]["croissant"]["raw_error"]
        row["croissant_scoped_error"]=s["product_count"]["croissant"]["scoped_error"]
        row["predicted_class_counts"]=json.dumps(dict(Counter(names[p["class_id"]] for p in s["raw_predictions"])))
        rows.append(row)
    with (OUT/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows,indent=2))

if __name__=="__main__":
    main()


