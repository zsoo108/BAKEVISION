"""Build separate synthetic stress scenes using held-out, labelled photos only."""
import random
from collections import defaultdict

from PIL import Image, ImageDraw, ImageOps

from prepare import DATA, IDS, OUT, dump, open_image, read

def main():
    audit=read(OUT/'data_audit.json')
    near=read(OUT/'leakage_audit.json')['review_candidates']
    excluded={r['other'] for r in near if r['other_split']=='test'}
    donors=defaultdict(list)
    for r in audit['records']:
        if r['split']=='test' and r['source'] not in excluded:
            donors[r['class_ids'][0]].append(OUT/r['path'])
    for r in read(OUT/'supplemental_boxes.json'):
        if r['split']=='test':
            donors[r['class_id']].append(r)
    assert set(donors)==set(IDS)
    rng=random.Random(915)
    width,height=640,480
    tray_dir=DATA/'stress'
    tray_dir.mkdir(exist_ok=True)
    records=[]
    layouts={'repeat':[(70,85),(250,85),(430,85)],'mixed':[(70,85),(260,100),(420,150)],
             'touching':[(90,110),(231,110),(372,110)],'occluded':[(105,123),(205,145),(305,170)],
             'angle':[(90,80),(265,100),(420,125)],'empty':[]}
    for n,(kind,layout) in enumerate(layouts.items()):
        for replicate in range(2):
            tile=Image.new('RGB',(width,height),[(165,158,146),(160,174,168)][replicate])
            draw=ImageDraw.Draw(tile)
            draw.rounded_rectangle((39,45,602,427),radius=40,fill=(211,210,205),
                                   outline=(92,96,93),width=6)
            draw.rounded_rectangle((53,59,587,412),radius=28,outline=(151,153,148),width=2)
            masks=[]
            parents=[]
            for j,(x,y) in enumerate(layout):
                c=IDS[(2*n+replicate+(j if kind!='repeat' else 0))%len(IDS)]
                row=rng.choice(donors[c])
                if isinstance(row,dict):
                    img=open_image(OUT.parents[1]/row['source'])
                    w,h=img.size
                    img=img.crop(tuple(round(k*s) for k,s in zip(row['xyxy_norm'],(w,h,w,h),strict=True)))
                    parents.append(row['source'])
                else:
                    img=open_image(row)
                    parents.append(row.relative_to(OUT).as_posix())
                img=ImageOps.fit(img,(144,136),Image.Resampling.LANCZOS)
                shape=Image.new('L',img.size)
                ImageDraw.Draw(shape).ellipse((0,0,img.width-1,img.height-1),fill=255)
                tile.paste(img,(x,y),shape)
                visible=Image.new('L',tile.size)
                visible.paste(shape,(x,y))
                for _,previous in masks:
                    previous.paste(0,(x,y),shape)
                masks.append((c,visible))
            if kind=='angle':
                affine=(1,-.22,48,.16,1,-40)
                tile=tile.transform(tile.size,Image.Transform.AFFINE,affine,Image.Resampling.BICUBIC,
                                    fillcolor=(165,158,146))
                masks=[(c,m.transform(m.size,Image.Transform.AFFINE,affine)) for c,m in masks]
            sample=f'{kind}_{replicate}'
            path=tray_dir/f'{sample}.jpg'
            tile.save(path,quality=90)
            records.append(dict(id='stress_'+sample,path=path.relative_to(OUT.parents[1]).as_posix(),
                 scope='full_visible_tray',group='synthetic_test',scenario=kind,parents=parents,ignore=[],
                 truth=[dict(class_id=c,box=m.getbbox()) for c,m in masks if m.getbbox()]))
    dump(OUT/'stress_scenes.json',records)
if __name__=='__main__':
    main()

