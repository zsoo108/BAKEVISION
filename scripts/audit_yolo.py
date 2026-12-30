"""Read-only dataset/model audit. No downloads, training, or source-file writes."""
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import torch
import yaml
from PIL import Image
import imagehash
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    cfg=yaml.safe_load((ROOT/'data/bread_clean/data.yaml').read_text(encoding='utf-8'))
    model=YOLO(str(ROOT/'models/best.pt'))
    report=dict(model_type=type(model.model).__name__, architecture=str(model.model.yaml),
                classes=model.names, cuda_available=torch.cuda.is_available(),
                checkpoint_train_metrics=model.ckpt.get('train_metrics'),
                checkpoint_train_args={k:v for k,v in model.ckpt.get('train_args',{}).items() if k in ['model','data','epochs','batch','imgsz','device','seed']},
                parameters=sum(p.numel() for p in model.model.parameters()),
                data={}, exact_cross_split_duplicates=[], invalid_labels=[], multi_object_images=0)
    hashes=defaultdict(list)
    perceptual=defaultdict(list)
    for split in ['train','valid','test']:
        directory=ROOT/'data/bread_clean'/split
        images=[p for p in (directory/'images').iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png']]
        objects=Counter(); multi=0
        for image in images:
            hashes[hashlib.sha256(image.read_bytes()).hexdigest()].append((split,image.name))
            label=directory/'labels'/(image.stem+'.txt')
            if not label.exists():
                report['invalid_labels'].append(str(label.relative_to(ROOT)));continue
            lines=[x for x in label.read_text().splitlines() if x.strip()]
            if len(lines)==1:
                with Image.open(image) as opened:
                    perceptual[int(lines[0].split()[0])].append((split,image.name,imagehash.phash(opened.convert('RGB'))))
            if len(lines)>1:multi+=1
            for line in lines:
                try:
                    cid,x,y,w,h=map(float,line.split())
                    assert cid.is_integer() and 0<=cid<8 and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1
                    objects[int(cid)]+=1
                except (ValueError,AssertionError):report['invalid_labels'].append(str(label.relative_to(ROOT)))
        report['data'][split]=dict(images=len(images),objects=dict(objects),multi_object_images=multi)
        report['multi_object_images']+=multi
    report['exact_cross_split_duplicates']=[v for v in hashes.values() if len({s for s,_ in v})>1]
    near=[]
    for cid,entries in perceptual.items():
        for i,(split,name,phash) in enumerate(entries):
            for other_split,other_name,other_hash in entries[i+1:]:
                if split!=other_split and phash-other_hash<=4:
                    near.append(dict(class_id=cid,left=[split,name],right=[other_split,other_name]))
    report['phash_cross_split_pair_count']=len(near)
    report['phash_cross_split_examples']=near[:10]
    with (ROOT/'products.csv').open(encoding='utf-8-sig') as f:
        import csv
        report['products']=list(csv.DictReader(line for line in f if line.strip()))
    assert list(model.names.values())==cfg['names']
    samples=[]
    # No labelled tray ground truth exists for this sample. These are sensitivity counts, not accuracy.
    for threshold in [.1,.25,.5]:
        started=time.perf_counter()
        result=model.predict(str(ROOT/'test_bread.jpg'),conf=threshold,imgsz=640,device='cpu',verbose=False)[0]
        samples.append(dict(confidence=threshold,detected=len(result.boxes),
                            counts=dict(Counter(int(b.cls[0]) for b in result.boxes)),
                            wall_seconds=time.perf_counter()-started,speed_ms=result.speed))
    report['unlabelled_sample_sensitivity']=samples
    report['evaluation_files']=[str(p.relative_to(ROOT)) for p in (ROOT/'runs').rglob('results.csv')]
    print(json.dumps(report,ensure_ascii=False,indent=2,default=str))


if __name__=='__main__':main()
