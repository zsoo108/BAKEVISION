"""Render saved predictions and frozen ground truth without running inference."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / "experiments/bplusplus_public_eval"
CACHED = ROOT / "experiments/yolo26_real_finetune_pilot/final_eval_20261124"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

truth, = read(EVAL / "evaluation_manifest.json")["samples"]
summary = read(HERE / "comparison.json")["rows"]
preds = [read(folder / filename)["samples"][0] for folder, filename in
         ((CACHED,"baseline.json"),(CACHED,"pilot.json"),(HERE,"dense298.json"))]
assert all(p["image_id"] == truth["image_id"] for p in preds)
with Image.open(EVAL / truth["path"]) as im:
    original = ImageOps.exif_transpose(im).convert("RGB")

fonts = Path("C:/Windows/Fonts")
def font(size, bold=False):
    return ImageFont.truetype(str(fonts / ("arialbd.ttf" if bold else "arial.ttf")), size)

W, H = 544, 408
page = Image.new("RGB", (1712, 1100), "#f2f5f8")
ink = ImageDraw.Draw(page)
ink.text((20,18), "BAKEVISION | Real tray development case", font=font(31, True), fill="#182c3c")
ink.text((21,58), f"{truth['image_id']}  |  Andrew Malone, CC BY 2.0  |  Conf. 0.25, input 640 px", font=font(18), fill="#364b5f")
ink.text((21,85), "Green: ground truth   Gray: ignored pastry   Orange: merged   Blue: other prediction", font=font(18), fill="#364b5f")

def box(frame, bounds, label, color):
    draw = ImageDraw.Draw(frame)
    x1,y1,x2,y2 = (round(v*(W/original.width if i%2==0 else H/original.height)) for i,v in enumerate(bounds))
    draw.rectangle((x1,y1,min(x2,W-1),min(y2,H-1)),outline=color,width=3)
    f = font(15, True)
    label_width = round(draw.textlength(label,font=f))+10
    lx = min(x1,W-label_width)
    ly = max(0,y1-21)
    draw.rectangle((lx,ly,lx+label_width,ly+20),fill=color)
    draw.text((lx+5,ly+2),label,fill="#152333",font=f)

titles = ["Original", "Ground truth", "YOLO26n baseline", "YOLO26n real5", "YOLO26n dense298"]
files = ["original", "ground_truth", "baseline", "real5", "dense298"]
for i,(title,file) in enumerate(zip(titles,files,strict=True)):
    x,y = 20+(i%3)*568, 128+(i//3)*492
    frame = original.resize((W,H),Image.Resampling.LANCZOS)
    lines = []
    if i == 0:
        lines = ["Original photo, no annotations"]
    elif i == 1:
        for n,g in enumerate(truth["objects"],1):
            box(frame,g["xyxy"],f"Croissant {n}","#98f1b0")
        for g in truth["ignore_objects"]:
            box(frame,g["xyxy"],"Ignored pastry","#d4dae1")
        lines = ["3 individual croissants"]
    else:
        sample,row = preds[i-2],summary[i-2]
        for n,p in enumerate(sample["raw_predictions"]):
            merged = n in sample["merged_indices"]
            ignored = n in sample["ignored_overlap_indices"]
            tag,color = ("merged","#ffbe84") if merged else ("ignored","#d4dae1") if ignored else ("other","#8bd0ff")
            label = ["bagel","croissant","custard cream bread","pizza bread","red bean bread","salt bread","soboro","white bread"][p["class_id"]]
            box(frame,p["box"],f"{label} {p['score']:.3f} ({tag})",color)
        counts=sample["product_count"]["croissant"]
        lines = [f"Individual {row['location_matches']}/3 | Merged {row['merged_boxes']} | Predicted croissants {counts['scoped']}"]
    ink.text((x,y),title,font=font(23, True),fill="#182c3c")
    page.paste(frame,(x,y+32))
    ink.text((x,y+447),lines[0],font=font(17),fill="#364b5f")
    frame.save(HERE/f"{file}_view.jpg",quality=94)

ink.text((1156,620),"Evaluation notes",font=font(23,True),fill="#182c3c")
for i,line in enumerate(["One repeatedly used real tray.",
                         "A merged box is not an individual match.",
                         "Matching threshold: IoU >= 0.50.",
                         "This image is a development case."]):
    ink.text((1156,664+33*i),line,font=font(19),fill="#364b5f")
page.save(HERE/"tray_comparison.jpg",quality=93)
print("Created",page.size,HERE/"tray_comparison.jpg")

