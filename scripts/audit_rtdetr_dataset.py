"""Read-only audit of the original and regrouped Roboflow bread exports."""
import csv
import hashlib
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageDraw


SPLITS = ('train', 'valid', 'test')
NAMES = ('bagel', 'croissant', 'custardcreambread', 'pizzabread', 'redbeanbread', 'saltbread', 'soboro', 'whitebread')
OUT = Path('artifacts/rtdetr_dataset_audit')


def scan(root):
    rows, issues = [], []
    for split in SPLITS:
        directory = root/split
        images = sorted(p for p in (directory/'images').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        for extra in sorted({p.stem for p in (directory/'labels').glob('*.txt')} - {p.stem for p in images}):
            issues.append([split, extra, 'orphan label'])
        for path in images:
            boxes = []
            label = directory/'labels'/f'{path.stem}.txt'
            if not label.is_file():
                issues.append([split,path.name,'missing label file'])
            else:
                for line in label.read_text(encoding='utf-8-sig').splitlines():
                    if not line.strip():
                        continue
                    try:
                        cls, x, y, w, h = line.split()
                        cls = int(cls)
                        x,y,w,h = map(float,(x,y,w,h))
                        if not (0 <= cls < 8 and 0 < w <= 1 and 0 < h <= 1 and
                                0 <= x-w/2+1e-6 <= x+w/2 <= 1+1e-6 and
                                0 <= y-h/2+1e-6 <= y+h/2 <= 1+1e-6):
                            raise ValueError('invalid box')
                        boxes.append((cls,x,y,w,h))
                    except ValueError:
                        issues.append([split,path.name,line])
            with Image.open(path) as raw:
                size = raw.size
                phash = int(str(imagehash.phash(raw.convert('RGB'))),16)
            rows.append(dict(split=split,path=str(path),boxes=boxes,size=size,phash=phash,
                             sha=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows,issues


def summarize(rows, issues):
    areas = [w*h for r in rows for _,_,_,w,h in r['boxes']]
    hashes = defaultdict(list)
    for row in rows:
        hashes[row['sha']].append(row)
    exact = [[r['path'] for r in group] for group in hashes.values() if len({r['split'] for r in group})>1]
    similar = []
    for a,b in itertools.combinations(rows,2):
        if a['split'] != b['split']:
            distance = (a['phash']^b['phash']).bit_count()
            if distance <= 5:
                similar.append(dict(a=a['path'],b=b['path'],distance=distance,splits=[a['split'],b['split']]))
    similar.sort(key=lambda p:p['distance'])
    classes = {}
    for cls,name in enumerate(NAMES):
        classes[name] = {s:dict(images=sum(any(b[0]==cls for b in r['boxes']) for r in rows if r['split']==s),
                                objects=sum(b[0]==cls for r in rows if r['split']==s for b in r['boxes'])) for s in SPLITS}
    axes = {}
    all_boxes = [b for r in rows for b in r['boxes']]
    for index,key in enumerate(('class_id','x','y','width','height')):
        if index:
            vals = [box[index] for box in all_boxes]
            q = statistics.quantiles(vals,n=100,method='inclusive')
            axes[key] = [min(vals),q[4],statistics.median(vals),q[94],max(vals)]
    q = statistics.quantiles(areas,n=100,method='inclusive')
    axes['area'] = [min(areas),q[4],statistics.median(areas),q[94],max(areas)]
    return dict(splits=Counter(r['split'] for r in rows), sizes=Counter(f'{w}x{h}' for w,h in (r['size'] for r in rows)),
                object_counts=Counter(len(r['boxes']) for r in rows), mixed_classes=sum(len({b[0] for b in r['boxes']})>1 for r in rows),
                classes=classes, issues=issues, exact_cross_split=exact, similar_cross_split=similar,
                box_quantiles_min_p05_p50_p95_max=axes,
                large_counts={str(t):sum(a>=t for a in areas) for t in (.6,.7,.8)},
                centers=Counter(f'{min(2,int(b[1]*3))},{min(2,int(b[2]*3))}' for b in all_boxes))


def sheet(rows, path):
    canvas=Image.new('RGB',(4*200, ((len(rows)+3)//4)*205),'#17212b')
    draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(rows):
        left,top=i%4*200,i//4*205
        with Image.open(row['path']) as raw:
            photo=raw.convert('RGB').resize((190,180))
        canvas.paste(photo,(left+5,top+21))
        text=f"{i+1:02} {row['split']} {NAMES[row['boxes'][0][0]]}" if row['boxes'] else f'{i+1:02} no box'
        draw.text((left+5,top+4),text,fill='white')
        for _,x,y,w,h in row['boxes']:
            draw.rectangle((left+5+(x-w/2)*190,top+21+(y-h/2)*180,
                            left+5+(x+w/2)*190,top+21+(y+h/2)*180),outline='#00ed77',width=2)
    canvas.save(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    audit={}
    for name in ('bread','bread_clean'):
        rows,issues=scan(Path('data')/name)
        stats=summarize(rows,issues)
        audit[name]=stats
        if name=='bread':
            picked=[]
            for cls in range(8):
                for split in SPLITS:
                    options=[r for r in rows if r['split']==split and any(b[0]==cls for b in r['boxes'])]
                    if options:
                        picked.append(options[len(options)//2])
            by_area=sorted((r for r in rows if r['boxes']),key=lambda r:r['boxes'][0][3]*r['boxes'][0][4])
            selected={r['path'] for r in picked}
            picked += [r for r in by_area[:4]+by_area[-4:] if r['path'] not in selected]
            sheet(picked,OUT/'label_samples.png')
            by_path={r['path']:r for r in rows}
            pairs=stats['similar_cross_split'][:8]
            sheet([by_path[p[k]] for p in pairs for k in ('a','b')],OUT/'cross_split_pairs.png')
            (OUT/'label_sample_index.json').write_text(json.dumps(picked,indent=2),encoding='utf-8')
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    with (OUT/'class_distribution.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file)
        writer.writerow(['dataset','class_id','class','split','images','objects'])
        for name,stats in audit.items():
            for cls,(label,splits) in enumerate(stats['classes'].items()):
                for split,counts in splits.items():
                    writer.writerow([name,cls,label,split,counts['images'],counts['objects']])


if __name__=='__main__':
    main()
