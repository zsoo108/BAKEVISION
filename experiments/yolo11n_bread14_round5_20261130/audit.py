import hashlib, json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

out=Path('experiments/yolo11n_bread14_round5_20261130')
def read(f):
    return json.loads(f.read_text(encoding='utf8'))
raw=read(out/'annotation_candidates.json')
boxes={0:(43,40,239,227),1:(382,53,501,167),2:(650,37,820,204),
       4:(369,320,485,439),5:(691,349,799,425),6:(37,534,183,700)}
added=[]
for i,box in boxes.items():
    r=raw[i]
    x,y=r['origin']
    w,h=r['size']
    item=r['row']
    a,b,c,d=box
    coords=[(a-x)/w,(b-y)/h,(c-x)/w,(d-y)/h]
    assert 0<=coords[0]<coords[2]<=1 and 0<=coords[1]<coords[3]<=1
    added.append(dict(id=f"manual_{i}",source=item['path'],split=item['split'],class_id=item['class_id'],
                      xyxy_norm=coords,group=item['group'],sha256=item['sha256'],source_url=item.get('source_url')))
(out/'supplemental_boxes.json').write_text(json.dumps(added,indent=2,ensure_ascii=False),encoding='utf8')
manifest=read(out/'data_audit.json')
sources={}
for r in manifest['records']+added:
    if 'source' in r:
        sources[r['source']]=(r['split'],r['sha256'])
for r in manifest['independent_trays']:
    sources[r['path']]=('independent_tray',r['sha256'])
def dhash(im):
    values=list(ImageOps.exif_transpose(im).convert('L').resize((9,8),Image.Resampling.LANCZOS).getdata())
    ans=0
    for i,pixel in enumerate(values):
        if i%9!=8:
            ans=(ans<<1)|int(pixel>values[i+1])
    return ans
by=[]
for path,(split,digest) in sources.items():
    p=Path(path)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,path
    with Image.open(p) as im:
        by.append((path,split,digest,dhash(im)))
matches=[]
for i,(p,s,d,h) in enumerate(by):
    for q,t,e,g in by[:i]:
        if t!=s and (distance:=(h^g).bit_count())<=4:
            matches.append(dict(source=p,split=s,other=q,other_split=t,hamming=distance,identical=d==e))
assert not any(x['identical'] for x in matches)
(out/'leakage_audit.json').write_text(json.dumps(dict(sources=dict(Counter(s for _,s,_,_ in by)),
    dhash_cross_split_max_hamming=4,review_candidates=matches),ensure_ascii=False,indent=2),encoding='utf8')
print('review candidates',len(matches))

