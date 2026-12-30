"""Summarize measured diagnostics and render the frozen photo overlays."""
from pathlib import Path
import csv
import json
from PIL import Image, ImageDraw, ImageFont

from evaluate_grid import EVAL, NAMES, OUT, read


def main():
    settings=read(OUT/"summary.json")["rows"]
    sample=read(EVAL/"evaluation_manifest.json")["samples"][0]
    original=Image.open(EVAL/sample["path"]).convert("RGB")
    width,height=400,300
    tile_w,tile_h=420,364
    canvas=Image.new("RGB", (3*tile_w,3*tile_h+66), "#f4f6fa")
    text=ImageDraw.Draw(canvas)
    font_directory=Path("C:/Windows/Fonts")
    font=ImageFont.truetype(str(font_directory/"arial.ttf"),15)
    bold=ImageFont.truetype(str(font_directory/"arialbd.ttf"),20)
    title=ImageFont.truetype(str(font_directory/"arialbd.ttf"),26)
    text.text((12,10),"BAKEVISION / YOLO26n merge diagnosis",font=title,fill="#192d40")
    text.text((12,42),"Photo: Andrew Malone, CC BY 2.0   |   Green: truth   |   Orange: merged   |   Blue: prediction",
              font=font,fill="#314a5d")

    def panel(index,heading,caption):
        x=index%3*tile_w+10
        y=index//3*tile_h+67
        text.text((x,y),heading,font=bold,fill="#192d40")
        text.text((x,y+328),caption,font=font,fill="#314a5d")
        img=original.resize((width,height),Image.Resampling.LANCZOS)
        return (x,y+25),img,ImageDraw.Draw(img)

    def box(draw,b,label,color,index):
        x,y,x2,y2=[int(round(v*(width/original.width if i%2==0 else height/original.height))) for i,v in enumerate(b)]
        draw.rectangle((x,y,min(width-1,x2),min(height-1,y2)),outline=color,width=2)
        if label:
            label_w=round(draw.textlength(label,font=font))+6
            l=max(0,min(x,width-label_w))
            t=max(0,min(y+17*(index%3),height-17))
            draw.rectangle((l,t,l+label_w,t+17),fill=color)
            draw.text((l+3,t),label,font=font,fill="#182536")

    pos,img,draw=panel(0,"Reference labels","3 croissants; gray marks the unknown pastry.")
    for j,g in enumerate(sample["objects"],1):
        box(draw,g["xyxy"],f"C{j}","#80f0ab",j)
    for g in sample["ignore_objects"]:
        box(draw,g["xyxy"],None,"#c9d0d7",0)
    canvas.paste(img,pos)
    rows=[]
    for i,r in enumerate(settings,1):
        s=read(OUT/f'{r["setting"]}.json')["real"]
        head="NMS" if r["nms"] else "NMS-free"
        pos,img,draw=panel(i,f'{head}  /  {r["input_size"]}  /  conf {r["conf"]:.2f}',
            f'Boxes {s["predictions"]}  |  Matches {s["croissant_correct"]}/3  |  Merged {s["merged_boxes"]}  |  {s["elapsed_ms"]:.1f} ms')
        for j,p in enumerate(s["predicted_boxes"]):
            color="#ffc185" if j in s["merged_indices"] else "#91dfff"
            label=f'{NAMES[p["class_id"]]} {p["score"]:.2f}'
            box(draw,p["box"],label,color,j)
        canvas.paste(img,pos)
        row={k:r[k] for k in ("setting","nms","input_size","conf")}
        for split in ("real","synthetic"):
            row.update({f"{split}_{k}":v for k,v in r[split].items()})
        rows.append(row)
    canvas.save(OUT/"real_8way_overlay.jpg",quality=94)
    with (OUT/"comparison.csv").open("x",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

