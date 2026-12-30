from pathlib import Path
import csv,json
from PIL import Image,ImageDraw,ImageFont,ImageOps
root=Path(__file__).resolve().parent
project=Path.cwd()
evaluation=project/'experiments/bplusplus_public_eval'
truth=json.loads((evaluation/'evaluation_manifest.json').read_text(encoding='utf8'))['samples'][0]
models=[json.loads((root/f'{n}.json').read_text()) for n in ('baseline','pilot')]
names=json.loads((root.parent/'pilot_config.json').read_text())['names']
assert all(m['samples'][0]['image_id']==truth['image_id'] for m in models)
regular='C:/Windows/Fonts/arial.ttf'
bold='C:/Windows/Fonts/arialbd.ttf'
font=lambda size: ImageFont.truetype(regular,size)
heading=lambda size: ImageFont.truetype(bold,size)
with Image.open(evaluation/truth['path']) as raw:
 original=ImageOps.exif_transpose(raw).convert('RGB')
tw=500
th=round(tw*original.height/original.width)
panel_width=524
canvas=Image.new('RGB',(panel_width*3,th+163),'#f3f5f8')
header=ImageDraw.Draw(canvas)
header.text((12,10),'BAKEVISION  |  YOLO26n real-tray evaluation',font=heading(28),fill='#172d3a')
header.text((12,46),f"{truth['image_id']}  |  Andrew Malone, CC BY 2.0  |  640 px, confidence 0.25",font=font(17),fill='#344b60')
results=[]
for k,(title,sample) in enumerate([('Ground truth',None),('YOLO26n baseline',models[0]['samples'][0]),('YOLO26n fine-tuned',models[1]['samples'][0])]):
 x=12+k*panel_width
 y=106
 header.text((x,74),title,font=heading(22),fill='#172d3a')
 frame=original.resize((tw,th),Image.Resampling.LANCZOS)
 draw=ImageDraw.Draw(frame)
 def box(xyxy,label,fill,number):
  ax,ay,bx,by=[round(v*(tw/original.width if i%2==0 else th/original.height)) for i,v in enumerate(xyxy)]
  draw.rectangle((ax,ay,min(tw-1,bx),min(th-1,by)),outline=fill,width=3)
  width=int(draw.textlength(label,font=heading(14)))+10
  left=min(tw-width,max(ax,0))
  top=max(0,min(th-21,ay if number!=2 else by-21))
  draw.rectangle((left,top,left+width,top+20),fill=fill)
  draw.text((left+4,top+2),label,font=heading(14),fill='#142033')
 if sample is None:
  for n,g in enumerate(truth['objects'],1): box(g['xyxy'],f'Croissant {n}','#8bf1aa',n)
  for g in truth['ignore_objects']:box(g['xyxy'],'Unidentified pastry (ignored)','#d1d5db',1)
  lines=['3 individually labeled croissants','Gray box marks the ignored pastry.']
 else:
  for n,p in enumerate(sample['raw_predictions']):
   cls=names[str(p['class_id'])]
   merged=n in sample['merged_indices']
   tag='merged' if merged else 'unmatched'
   box(p['box'],f'{n+1}. {cls} {p["score"]:.3f} ({tag})','#ffc28e' if merged else '#85d8ff',n+1)
   results.append({'model':title,'index':n+1,'class_id':p['class_id'],'class_name':cls,'confidence':p['score'],
                   **dict(zip(('x1','y1','x2','y2'),p['box'])),'merged':merged})
  count=sample['product_count']['croissant']
  lines=[f'Individual matches {sample["location_matches"]}/3  |  Merged boxes {sample["merged_boxes"]}',
         f'Predicted croissants {count["scoped"]}  |  Count error {count["scoped_error"]:+}']
 canvas.paste(frame,(x,y))
 for i,line in enumerate(lines):header.text((x,y+th+8+i*21),line,font=font(17),fill='#344b60')
 name=('ground_truth','baseline_overlay','pilot_overlay')[k]
 frame.save(root/f'{name}.jpg',quality=95)
canvas.save(root/'tray_comparison.jpg',quality=95)
with (root/'predicted_boxes.csv').open('w',encoding='utf-8-sig',newline='') as file:
 writer=csv.DictWriter(file,fieldnames=list(results[0]))
 writer.writeheader();writer.writerows(results)
print(root/'tray_comparison.jpg',canvas.size)

