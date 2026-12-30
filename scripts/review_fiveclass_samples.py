"""Read-only image/annotation QA and review sheets for an acquired sample round.

No inferred boxes, no model inference/training, no original dataset writes.
Visual class correctness and missing-object labels require human review.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image,ImageOps
import imagehash

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('round');args=parser.parse_args()
    folder=Path(args.round).resolve()
    if not folder.is_relative_to(ROOT/'data'/'bread20_samples'):raise ValueError('Invalid review root')
    records=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    existing={};existing_phashes=[]
    for p in (ROOT/'data'/'bread_clean').glob('*/images/*'):
        if p.suffix.lower() not in ['.jpg','.jpeg','.png']:continue
        existing.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(),[]).append(str(p.relative_to(ROOT)))
        try:
            with Image.open(p) as im:existing_phashes.append((int(str(imagehash.phash(im.convert('RGB'))),16),str(p.relative_to(ROOT))))
        except Exception:pass
    reviewed=[];new_hashes={};new_phashes=[]
    for r in records:
        item=dict(r);path=ROOT/r['image_path'];issues=[];boxes=[]
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                width,height=im.size
                item['width']=width;item['height']=height;item['format']=im.format
                if width*height>20_000_000:raise ValueError('image exceeds 20 megapixel review limit')
                im=im.convert('RGB');ph=int(str(imagehash.phash(im)),16)
            if min(width,height)<400:issues.append('low_resolution_under_400')
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=r['sha256']:issues.append('hash_mismatch')
            if digest in existing:issues.append('exact_duplicate_existing_dataset')
            if digest in new_hashes:issues.append('exact_duplicate_new_sample')
            item['duplicate_of']=existing.get(digest,[])+([new_hashes[digest]] if digest in new_hashes else [])
            near=[sample for value,sample in new_phashes+existing_phashes if (ph^value).bit_count()<=4]
            item['near_duplicates_phash_le4']=near[:20]
            if near:issues.append('near_duplicate_review')
            new_hashes.setdefault(digest,r['sample_id']);new_phashes.append((ph,r['sample_id']))
            item['phash']=f'{ph:016x}'
            if r.get('bbox_label_path'):
                for index,line in enumerate((ROOT/r['bbox_label_path']).read_text().splitlines()):
                    if not line.strip():continue
                    values=list(map(float,line.split()))
                    if len(values)!=5:issues.append('invalid_label_columns');continue
                    cid,x,y,w,h=values
                    finite=all(math.isfinite(v) for v in values)
                    valid=finite and cid.is_integer() and int(cid)==r['target_class_id'] and w>0 and h>0 and 0<=x-w/2<=x+w/2<=1.000001 and 0<=y-h/2<=y+h/2<=1.000001
                    if not valid:issues.append('invalid_bbox_coordinates')
                    if w>=.98 and h>=.98:issues.append('near_full_image_box_review')
                    boxes.append(dict(class_id=int(cid),xywhn=[x,y,w,h],coordinate_valid=valid))
                if not boxes:issues.append('empty_source_label')
            else:issues.append('unlabelled_no_bbox')
            item['boxes']=boxes;item['coordinate_valid_boxes']=sum(b['coordinate_valid'] for b in boxes)
            item['decode_ok']=True
        except Exception as exc:
            issues.append('image_or_label_read_error');item['error']=str(exc)[:220];item['decode_ok']=False
        item['automated_flags']=sorted(set(issues));item['visual_review']='pending';reviewed.append(item)
    (folder/'automated_review.json').write_text(json.dumps(reviewed,ensure_ascii=False,indent=2),encoding='utf-8')
    for cid in [8,11,13,17,19]:
        group=[r for r in reviewed if r['target_class_id']==cid]
        if not group:continue
        for offset in range(0,len(group),8):
            page=group[offset:offset+8];fig,axes=plt.subplots(2,4,figsize=(16,10))
            for ax in axes.flat:ax.axis('off')
            for index,(ax,r) in enumerate(zip(axes.flat,page)):
                try:
                    with Image.open(ROOT/r['image_path']) as opened:im=opened.convert('RGB')
                    ax.imshow(im);width,height=im.size
                    for box in r.get('boxes',[]):
                        x,y,w,h=box['xywhn'];ax.add_patch(Rectangle(((x-w/2)*width,(y-h/2)*height),w*width,h*height,fill=False,color='red',linewidth=2))
                    state='SOURCE BOX / REVIEW PENDING' if r.get('boxes') else 'UNLABELLED / NO BOX'
                    ax.set_title(f'{offset+index+1:02d} {r["sample_id"]}\n{r["target_class"]}\n{state}',fontsize=8)
                except Exception:ax.set_title(r['sample_id']+'\nDECODE ERROR',fontsize=8)
            fig.suptitle(f'Class {cid}: candidate photos, NOT approved training data',fontsize=14)
            fig.tight_layout();fig.savefig(folder/'visualizations'/f'class_{cid}_page_{offset//8+1}.png',dpi=120);plt.close(fig)
    print(json.dumps({'files':len(reviewed),'classes':dict(Counter(r['target_class_id'] for r in reviewed)),
                      'decode_failures':sum(not r['decode_ok'] for r in reviewed),'source_boxes':sum(len(r.get('boxes',[])) for r in reviewed),
                      'coordinate_valid_boxes':sum(r.get('coordinate_valid_boxes',0) for r in reviewed)},indent=2),flush=True)


if __name__=='__main__':main()
