"""Record visually screened public crops and keep real tray scenes evaluation-only."""
from collections import Counter
from features import OUT, ROOT, baseline, crop, digest, read, save
import cv2
import numpy as np

# Indexed against the reviewed manifest. xyxy entries are fractions of the original photograph.
# 'reviewed' reuses boxes only after checking the photograph and recorded provenance.
SELECT = {
    0: ('valid', (.04,.03,.85,.91)), 3: ('train', (.04,.32,.60,.95)),
    4: ('train','reviewed'), 6: ('train','reviewed'), 7: ('test', None),
    8: ('train','reviewed'),
    10: ('valid', (.23,.24,.73,.90)), 11: ('train','reviewed'),
    13: ('train','reviewed'), 14: ('test', (.05,.22,.77,.85)), 17: ('train', (.13,.10,.89,.87)),
    18: ('train',(.04,.27,.53,.99)), 20: ('valid', (.40,.08,.99,.91)), 24: ('test', (.11,.06,.94,.77)),
    27: ('train',(.14,.40,.74,.90)),
    28: ('train',(.26,.54,.63,.99)), 32: ('valid',(.33,.29,.68,.72)),
    34: ('train',(.13,.19,.81,.92)), 36: ('test',(.03,.25,.60,.95)),
    50: ('train',(.08,.06,.88,.97)),
    42: ('train','reviewed'), 43: ('valid',(.25,.02,.77,.58)), 44: ('train','reviewed'),
    45: ('test',(.08,.09,.95,.92)), 46: ('train',(.18,.25,.52,.68)),
    47: ('train',(.16,.31,.98,.92)),
}


def normalized(box):
    assert len(box) == 4 and all(0 <= value <= 1 for value in box)
    x1, y1, x2, y2 = box
    assert x2 > x1 and y2 > y1
    return [(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1]


def perceptual(path):
    image = crop({'path':path}).convert('L').resize((32,32))
    values = cv2.dct(np.asarray(image, dtype=np.float32))[:8,:8].ravel()
    # Compare the 63 AC coefficients. Exact source hashes are checked separately.
    return values[1:] > np.median(values[1:])


def main():
    original = baseline()
    metadata = read(ROOT / 'data/bread20_samples/20261116_finalreview_v2/reviewed_manifest.json')
    reviews = read(ROOT / 'data/bread20_recheck_v1/reviews.json')['reviews']
    rows, sources, discarded = [], {}, []
    prior_hashes = {r['sha256'] for r in original}
    author_splits = {}
    for i,(split, region) in SELECT.items():
        meta = metadata[i]
        sid = meta['sample_id']
        class_id = meta['target_class_id']
        origin = ROOT / meta['image_path']
        name = origin.relative_to(ROOT).as_posix()
        assert meta['license'] in {'CC0','CC BY 2.0','CC BY 3.0','CC BY-SA 2.0','CC BY-SA 3.0',
                                    'CC BY-SA 4.0','CC BY 2.0 (image metadata)'}
        assert meta['source_url'] and meta['license_url'] and meta['author']
        sha = digest(origin)
        assert sha == meta['sha256'] and sha not in prior_hashes
        phash = perceptual(name)
        duplicate = [(other_id, other_split) for other_id,(other_hash,other_phash,other_split) in sources.items()
                     if sha == other_hash or np.count_nonzero(phash != other_phash) <= 5]
        if duplicate:
            discarded.append([sid,duplicate])
            continue
        author = meta['author'].casefold().strip()
        assert author_splits.setdefault(author,split) == split, (author,split)
        sources[sid] = (sha,phash,split)
        if region == 'reviewed':
            review = reviews[sid]
            assert review['status']=='fit' and review['checks']['rights_checked'] and review['checks']['class_correct']
            assert all(box['class_id'] == class_id for box in review['boxes'])
            visible = sorted(review['boxes'],key=lambda b:b['w']*b['h'],reverse=True)
            boxes = [[box[k] for k in ('x','y','w','h')] for box in visible[:3]]
        else:
            boxes = [normalized(region) if region else None]
        for j,box in enumerate(boxes):
            if box:
                x,y,w,h=box
                assert w>0 and h>0 and 0<=x-w/2<x+w/2<=1.000001 and 0<=y-h/2<y+h/2<=1.000001
            rows.append(dict(id=f'{sid}_{j}',path=name,sha256=sha,bbox=box,class_id=class_id,split=split,
                group='external:'+author,kind='screened_public_photo',license=meta['license'],license_url=meta['license_url'],
                source_url=meta['source_url'],author=meta['author']))
    groups = {(r['class_id'],r['split']) for r in rows}
    assert all((label,split) in groups for label in {r['class_id'] for r in rows}
               for split in ('train','valid','test'))
    save(OUT/'extras.json',rows)
    save(OUT/'data_audit.json',dict(base=len(original),extra_boxes=len(rows),extra_originals=len(sources),
        duplicate_rejections=discarded, extra_counts=[(k[0],k[1],v) for k,v in Counter(
        (r['class_id'],r['split']) for r in rows).items()]))


if __name__ == '__main__':
    main()
