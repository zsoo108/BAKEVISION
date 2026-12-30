"""Offline manual-coordinate conversion and review evidence. Never trains a model."""
from pathlib import Path
import csv
import hashlib
import html
import json
from collections import Counter
from PIL import Image, ImageDraw, ImageOps
import imagehash

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/bread20_samples/20261116_finalreview_v2'
OLD = ROOT / 'data/bread20_samples/20261116_fiveclass_v1'


def rel(p):
    return p.relative_to(ROOT).as_posix()


def dump(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def run():
    manual = json.loads((OUT/'manual_review.json').read_text(encoding='utf-8'))
    old = json.loads((OLD/'reviewed_manifest.json').read_text(encoding='utf-8'))
    new = json.loads((OUT/'acquisition/manifest.json').read_text(encoding='utf-8'))
    allrows = []
    checks = []
    for source in old + new:
        row = dict(source)
        sid = row['sample_id']
        if sid == 'commons_c13_1048715' and not row.get('author'):
            row['author'] = '저작자 미확인; 파일 이력 업로더 Kunshi (저작자로 단정하지 않음)'
            row['creator_verified'] = False
        isnew = sid in manual['new_samples']
        decision = manual['new_samples'][sid] if isnew else manual['old_samples'][sid]
        status, note = decision if isnew else (decision['status'], decision['note'])
        row.update(status_v2=status, note_v2=note, training_approved=False,
                   independent_human_review=False, origin_round='new_v2' if isnew else 'preserved_v1')
        row['scene_group'] = row.get('scene_group', '')
        groups = {
            'commons_c11_127002193': 'commons_stroud_half_eaten',
            'commons_c11_127002627': 'commons_stroud_half_eaten',
            'commons_c11_22852462': 'commons_breads_on_oak_whole_cut',
            'commons_c11_22852463': 'commons_breads_on_oak_whole_cut',
            'commons_c17_99356210': 'commons_cafe2_egg_coconut',
            'commons_c17_99359558': 'commons_cafe2_egg_coconut',
            'commons_c17_99359557': 'commons_cafe2_egg_coconut',
            'commons_c13_33978871': 'commons_perkins_melonpan_sides',
            'commons_c13_33978888': 'commons_perkins_melonpan_sides',
        }
        row['scene_group'] = groups.get(sid, row.get('scene_group', ''))
        path = ROOT / row['image_path']
        with Image.open(path) as opened:
            opened.load()
            row['width'], row['height'] = opened.size
            row['exif_orientation'] = opened.getexif().get(274, 1)
            im = opened.convert('RGB')
        row['decode_ok'] = True
        row['sha256_matches'] = hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        row['phash_v2'] = str(imagehash.phash(im))
        row['manual_boxes_xywhn'] = []
        row['draft_label_path'] = None
        row['reviewed_label_path'] = None
        boxes = []
        if not isnew and row['target_class_id'] == 8:
            preview = Image.open(OUT/'previews'/f'{sid}.jpg')
            pw, ph = preview.size
            for x1, y1, x2, y2 in decision.get('boxes', []):
                assert 0 <= x1 < x2 <= pw and 0 <= y1 < y2 <= ph, (sid, pw, ph)
                boxes.append([(x1+x2)/(2*pw), (y1+y2)/(2*ph), (x2-x1)/pw, (y2-y1)/ph])
            row['manual_boxes_xywhn'] = boxes
            if boxes:
                p = OUT/'labels_draft'/f'{sid}.txt'
                p.write_text(''.join('8 '+' '.join(f'{v:.8f}' for v in b)+'\n' for b in boxes), encoding='utf-8')
                row['draft_label_path'] = rel(p)
        elif not isnew:
            boxes = [b['xywhn'] for b in row['boxes']]
        row['display_box_count'] = len(boxes)
        row['reviewed_candidate_boxes'] = len(boxes) if status == 'reviewed_candidate' else 0
        if status == 'reviewed_candidate':
            p = OUT/'labels_reviewed'/f'{sid}.txt'
            p.write_text(''.join(str(row['target_class_id'])+' '+' '.join(f'{v:.8f}' for v in b)+'\n' for b in boxes), encoding='utf-8')
            row['reviewed_label_path'] = rel(p)
        # Geometry checks use serialized YOLO files, not just the input arrays.
        for key in ['draft_label_path', 'reviewed_label_path']:
            if row[key]:
                for line in (ROOT/row[key]).read_text().splitlines():
                    fields = line.split(); assert len(fields) == 5
                    cid = int(fields[0]); x,y,w,h = map(float,fields[1:])
                    assert cid == row['target_class_id'] and w > 0 and h > 0
                    assert min(x-w/2, y-h/2) >= -1e-7 and max(x+w/2, y+h/2) <= 1+1e-7
        preview = im.copy(); preview.thumbnail((1000,800))
        canvas = Image.new('RGB',(preview.width,preview.height+55),'white'); canvas.paste(preview,(0,55))
        d = ImageDraw.Draw(canvas)
        color = '#14804a' if status == 'reviewed_candidate' else '#a65f00'
        d.text((6,5), sid, fill='black');d.text((6,23), status+' | NOT TRAINING APPROVED', fill=color)
        for n,(x,y,w,h) in enumerate(boxes,1):
            xy=((x-w/2)*preview.width,(y-h/2)*preview.height+55,(x+w/2)*preview.width,(y+h/2)*preview.height+55)
            d.rectangle(xy,outline=color,width=3);d.text((xy[0]+3,xy[1]+3),f'{row["target_class_id"]}:{n}',fill=color,stroke_width=1,stroke_fill='white')
        if not boxes:d.text((6,39),'UNLABELLED' if isnew else 'NO NEW LABEL: SEE NOTES',fill='red')
        vp=OUT/'visualizations'/f'{sid}.jpg';canvas.save(vp,quality=92)
        row['visualization_path']=rel(vp)
        allrows.append(row)
    # Compare all images within rounds; compare genuinely new downloads with old clean data.
    pairs=[]
    for i,a in enumerate(allrows):
        for b in allrows[i+1:]:
            distance=imagehash.hex_to_hash(a['phash_v2'])-imagehash.hex_to_hash(b['phash_v2'])
            if a['sha256']==b['sha256'] or distance <= 4:
                pairs.append({'a':a['sample_id'],'b':b['sample_id'],'exact':a['sha256']==b['sha256'],'phash_distance':distance})
    baseline=[]
    for p in (ROOT/'data/bread_clean').rglob('*'):
        if p.suffix.lower() in ['.jpg','.jpeg','.png']:
            with Image.open(p) as im: baseline.append((rel(p),hashlib.sha256(p.read_bytes()).hexdigest(),imagehash.phash(im)))
    oldmatches=[]
    for a in allrows:
        if a['origin_round']!='new_v2':continue
        for path,sha,ph in baseline:
            dist=imagehash.hex_to_hash(a['phash_v2'])-ph
            if sha==a['sha256'] or dist<=4:oldmatches.append({'sample':a['sample_id'],'old_image':path,'exact':sha==a['sha256'],'phash_distance':dist})
    dump('duplicate_review.json',{'within_round_candidates':pairs,'new_vs_old_clean_candidates':oldmatches,'old_clean_images_checked':len(baseline),'phash_threshold':4,'limitation':'pHash is screening only; scene groups from visual inspection also apply'})
    dump('reviewed_manifest.json',allrows)
    fields=['sample_id','target_class_id','origin_round','status_v2','display_box_count','reviewed_candidate_boxes','draft_label_path','reviewed_label_path','scene_group','note_v2','source_url','license','license_url','author','image_path','visualization_path','training_approved','independent_human_review']
    with (OUT/'sample_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(allrows)
    summary=[]
    for cid in [8,11,13,17,19]:
        rs=[r for r in allrows if r['target_class_id']==cid]
        summary.append(dict(class_id=cid,images_available=len(rs),new_downloaded=sum(r['origin_round']=='new_v2' for r in rs),
            draft_label_images=sum(bool(r['draft_label_path']) for r in rs),draft_boxes=sum(len(r['manual_boxes_xywhn']) for r in rs),
            reviewed_candidate_images=sum(r['status_v2']=='reviewed_candidate' for r in rs),reviewed_candidate_boxes=sum(r['reviewed_candidate_boxes'] for r in rs),
            unlabelled_candidate_images=sum(r['status_v2']=='unlabelled_candidate' for r in rs),held_images=sum(r['status_v2'].startswith('hold') for r in rs),excluded_images=sum(r['status_v2'].startswith('exclude') for r in rs),training_approved_objects=0))
    dump('class_summary.json',summary)
    # Preserve every existing inventory cell, append this review's columns only.
    inventory=ROOT/'data/bread20_preparation/class_inventory.csv'
    before=list(csv.DictReader((OUT/'metadata/class_inventory_before.csv').open(encoding='utf-8-sig')))
    columns=['v2_review_round','v2_images_available','v2_new_downloaded','v2_draft_label_images','v2_draft_boxes','v2_reviewed_candidate_images','v2_reviewed_candidate_boxes','v2_unlabelled_candidate_images','v2_held_images','v2_excluded_images','v2_training_approved_objects']
    result=[]
    for item in before:
        row=dict(item)
        row.update({k:'' for k in columns})
        match=next((s for s in summary if s['class_id']==int(row['class_id'])),None)
        if match:
            row['v2_review_round']=OUT.name
            for k in columns[1:]:row[k]=match[k[3:]]
        result.append(row)
    with inventory.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(before[0])+columns);w.writeheader();w.writerows(result)
    # Attribution follows original image licenses; overlays and resizing are declared.
    attribution=['# 파일별 출처와 이용 조건','기존 이미지의 원본은 v1에 보존. 신규 사진은 Commons 제공 1280px 미리보기(작은 원본은 원본 크기). 미리보기·박스 시각화는 크기 조정 및 주석 추가한 파생물이다. CC BY-SA 사진의 해당 파생물에는 원본과 같은 SA 조건을 유지한다. 라벨은 보조자가 수동 좌표 선택한 검토 초안이며 정답 또는 독립 사람 검수 완료로 배포하지 않는다.','']
    for row in allrows:
        attribution.extend([f'## {row["sample_id"]}',f'- 출처: {row["source_url"]}',f'- 저작자: {row["author"]}',f'- 라이선스: [{row["license"]}]({row["license_url"]})',f'- 원본 버전: {row.get("source_version","")}',f'- 주석 출처: {"Open Images source boxes, CC BY 4.0" if row["target_class_id"]==19 else "new assistant manual-coordinate draft" if row["draft_label_path"] else "no bounding box annotation"}',''])
    (OUT/'ATTRIBUTION.md').write_text('\n'.join(attribution),encoding='utf-8')
    e=lambda s:html.escape(str(s))
    sections=[]
    for row in allrows:
        src=Path(row['image_path']);vp=Path(row['visualization_path'])
        # os.path.relpath handles old-round images; turn Windows separators into URLs.
        import os
        original=os.path.relpath(ROOT/src,OUT).replace('\\','/')
        annotated=os.path.relpath(ROOT/vp,OUT).replace('\\','/')
        sections.append(f'<article><h2>{e(row["sample_id"])}</h2><b>{e(row["status_v2"])}</b><p>{e(row["note_v2"])}</p><div><figure><img src="{e(original)}"><figcaption>원본 / 확보 파일</figcaption></figure><figure><img src="{e(annotated)}"><figcaption>검수 결과 · 정답/학습 승인 아님</figcaption></figure></div><p><a href="{e(row["source_url"])}">출처</a> · {e(row["author"])} · <a href="{e(row["license_url"])}">{e(row["license"])}</a></p></article>')
    (OUT/'review_gallery.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>빵 데이터 v2 검수</title><style>body{font:16px sans-serif;background:#faf9f5;max-width:1400px;margin:auto;padding:24px}article{background:white;padding:20px;margin:24px 0}article div{display:flex;gap:16px}figure{width:50%;margin:0}img{width:100%;max-height:700px;object-fit:contain}h2{font-size:18px;overflow-wrap:anywhere}@media(max-width:700px){article div{display:block}figure{width:100%}}</style><h1>신규 빵 데이터 재검수</h1><p>보조자 시각 재검수·수동 좌표 초안. 독립 검수자 승인 없음. 학습 승인 0. 녹색=재검수 후보, 주황=보류/제외 박스. 새 3종은 미라벨.</p>'+''.join(sections)+'</html>',encoding='utf-8')
    protected=json.loads((OUT/'metadata/protected_before.json').read_text())
    protection={p:(ROOT/p).is_file() and hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in protected.items()}
    dump('protection_check.json',protection)
    checks={'all_53_images_decoded':len(allrows)==53 and all(r['decode_ok'] for r in allrows),'download_hashes_match':all(r['sha256_matches'] for r in allrows),'protected_files_unchanged':all(protection.values()),'old_inventory_cells_preserved':all(all(str(a[k])==str(b[k]) for k in a) for a,b in zip(before,result)),'no_training_approval':all(not r['training_approved'] for r in allrows),'class_ids_fixed':set(r['target_class_id'] for r in allrows)=={8,11,13,17,19},'normalized_labels_valid':True}
    dump('validation_results.json',{'checks':checks,'all_passed':all(checks.values()),'limitations':['No independent second reviewer','No trained model, inference or tray capture','New 3 classes remain unlabelled']})
    assert all(checks.values())
    print(json.dumps(summary,ensure_ascii=True,indent=2));print('validation PASS')


if __name__=='__main__':run()
