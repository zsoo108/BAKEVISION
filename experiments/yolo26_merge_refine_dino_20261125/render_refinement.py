"""Create a comparison image and CSVs from the completed offline run."""
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

out=Path(__file__).resolve().parent
doc=json.loads((out/'results.json').read_text())
truth=doc['truth']
stage=doc['results']
name={v:k for k,v in doc['settings']['class_map'].items()}
with Image.open(Path('experiments/bplusplus_public_eval')/truth['path']) as f:
 original=ImageOps.exif_transpose(f).convert('RGB')

def font(size,bold=False):
 return ImageFont.truetype('C:/Windows/Fonts/'+('arialbd.ttf' if bold else 'arial.ttf'),size)

width=450
height=round(width*original.height/original.width)
cw=width+24
ch=height+86
page=Image.new('RGB',(2*cw,3*ch+78),'#f3f5f8')
draw=ImageDraw.Draw(page)
draw.text((12,9),'BAKEVISION / Crop refinement on one real tray',font=font(25,True),fill='#15283a')
draw.text((12,45),'Andrew Malone / CC BY 2.0   |   Orange: merged   Blue: prediction   Gray: ignore',font=font(15),fill='#344b60')
cases=[('GT','Ground truth'),('B_full','B / DINO + CLIP full image'),('A_baseline','A / YOLO26n baseline'),
       ('C_baseline','C / Baseline crop refinement'),('A_pilot','A / YOLO26n fine-tuned'),
       ('C_pilot','C / Fine-tuned crop refinement')]
for index,(key,title) in enumerate(cases):
 x,y=index%2*cw+12,index//2*ch+76
 draw.text((x,y),title,font=font(19,True),fill='#15283a')
 frame=original.resize((width,height),Image.Resampling.LANCZOS)
 pen=ImageDraw.Draw(frame)
 def mark(bounds,label,color,order):
  a,b,c,d=[round(v*(width/original.width if i%2==0 else height/original.height)) for i,v in enumerate(bounds)]
  pen.rectangle((a,b,min(width-1,c),min(height-1,d)),outline=color,width=3)
  text_w=round(pen.textlength(label,font=font(12,True)))+8
  left=max(0,min(width-text_w,a))
  top=max(0,min(height-18,b if order%2==0 else d-18))
  pen.rectangle((left,top,left+text_w,top+17),fill=color)
  pen.text((left+4,top+1),label,font=font(12,True),fill='#132432')
 if key=='GT':
  for i,r in enumerate(truth['objects']): mark(r['xyxy'],f'Croissant {i+1}','#8bedaa',i)
  for r in truth['ignore_objects']:mark(r['xyxy'],'Unknown pastry','#d3d5da',0)
  status='Three separately labeled croissants'
 else:
  r=stage[key]
  for i,p in enumerate(r['raw_predictions']):
   color='#ffc491' if i in r['merged_indices'] else '#d3d5da' if i in r['ignored_overlap_indices'] else '#89d8ff'
   mark(p['box'],f'{name[p["class_id"]]} {p["score"]:.3f}',color,i)
  status=f'IoU matches {r["location_matches"]}/3   SKU matches {r["class_correct"]}/3   Merged {r["merged_boxes"]}   {r["ms"]:.0f} ms'
 page.paste(frame,(x,y+26))
 draw.text((x,y+height+35),status,font=font(15),fill='#344b60')
page.save(out/'comparison.jpg',quality=94)
fields=['method','location_matches','sku_matches','croissant_count','croissant_count_error','merged','duplicates',
        'false_positives_excluding_ignore','ignored','cpu_ms','time_type']
with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as file:
 writer=csv.writer(file);writer.writerow(fields)
 for k,r in stage.items():
  c=r['product_count']['croissant']
  writer.writerow([k,r['location_matches'],r['class_correct'],c['scoped'],c['scoped_error'],r['merged_boxes'],
    r['duplicate_pairs'],r['false_positives_excluding_ignore'],len(r['ignored_overlap_indices']),round(r['ms'],2),
    r.get('time_type','warmup then 3 trial median')])
with (out/'predicted_boxes.csv').open('w',encoding='utf-8-sig',newline='') as file:
 writer=csv.writer(file);writer.writerow(['method','index','origin','class_id','class','confidence','clip_score','x1','y1','x2','y2'])
 items={k:r['raw_predictions'] for k,r in stage.items()}
 items.update({f'unfused_crop_{k}':r['predictions'] for k,r in doc['crops'].items() if k!='full'})
 for k,predictions in items.items():
  for i,r in enumerate(predictions):
   writer.writerow([k,i,r['origin'],r['class_id'],name[r['class_id']],r['score'],r.get('clip_score'),*r['box']])

