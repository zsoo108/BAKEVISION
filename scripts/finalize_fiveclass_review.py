"""Merge explicit visual decisions, render evidence, update sample-only inventory fields."""
import csv
import hashlib
import html
import json
import math
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ROUND=ROOT/'data/bread20_samples/20261116_fiveclass_v1'
TARGETS={8:'chocolate_muffin',11:'pain_au_chocolat',13:'melon_bread',17:'egg_tart',19:'pretzel'}


def draw(ax,row):
    with Image.open(ROOT/row['image_path']) as opened:im=opened.convert('RGB')
    ax.imshow(im);width,height=im.size
    for box in row.get('boxes',[]):
        x,y,w,h=box['xywhn'];ax.add_patch(Rectangle(((x-w/2)*width,(y-h/2)*height),w*width,h*height,fill=False,color='#d14c34',linewidth=2))
    state='FIRST PASS: SOURCE BOX OK' if row['image_decision']=='source_bbox_first_pass' else 'UNLABELLED: NEED BOXES' if row['image_decision']=='unlabelled_candidate_pass' else 'HOLD: SEE REVIEW NOTES'
    ax.set_title(row['sample_id']+'\n'+row['target_class']+'\n'+state,fontsize=8)
    ax.axis('off')


def main():
    auto=json.loads((ROUND/'automated_review.json').read_text(encoding='utf-8'))
    manual=json.loads((ROUND/'manual_decisions.json').read_text(encoding='utf-8'))
    assert {r['sample_id'] for r in auto}==set(manual['decisions'])
    reviewed=[]
    for item in auto:
        row=dict(item);row.update(manual['decisions'][row['sample_id']]);row['visual_review']='first_pass_completed';row['training_approved']=False
        reviewed.append(row)
    (ROUND/'reviewed_manifest.json').write_text(json.dumps(reviewed,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['sample_id','target_class_id','target_class','image_path','bbox_label_path','width','height','decode_ok','bbox_count','coordinate_valid_boxes','visually_passed_boxes','image_decision','bbox_decision','visual_class_match','scene_group','note','source_url','license','author','sha256']
    with (ROUND/'sample_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(reviewed)
    issues=[r for r in reviewed if r['image_decision'].startswith('hold') or r.get('scene_group') or r['automated_flags']]
    with (ROUND/'review_issues.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+['automated_flags'],extrasaction='ignore');writer.writeheader();writer.writerows(issues)
    for cid in TARGETS:
        group=[r for r in reviewed if r['target_class_id']==cid]
        if not group:continue
        fig,axes=plt.subplots(math.ceil(len(group)/4),4,figsize=(16,5*math.ceil(len(group)/4)),squeeze=False)
        for ax in axes.flat:ax.axis('off')
        for ax,row in zip(axes.flat,group):draw(ax,row)
        fig.suptitle(f'{TARGETS[cid]}: first-pass review, NOT training-approved',fontsize=15)
        fig.tight_layout();fig.savefig(ROUND/'visualizations'/f'class_{cid}_reviewed.png',dpi=120);plt.close(fig)
        for row in group:
            if row.get('boxes'):
                fig,ax=plt.subplots(figsize=(10,8));draw(ax,row);fig.tight_layout();fig.savefig(ROUND/'visualizations'/(row['sample_id']+'_annotated.png'),dpi=120);plt.close(fig)
    summary=[]
    for cid,name in TARGETS.items():
        rows=[r for r in reviewed if r['target_class_id']==cid]
        summary.append(dict(class_id=cid,name=name,downloaded_images=len(rows),source_label_images=sum(bool(r.get('bbox_label_path')) for r in rows),
            source_boxes=sum(len(r.get('boxes',[])) for r in rows),coordinate_valid_boxes=sum(r.get('coordinate_valid_boxes',0) for r in rows),
            first_pass_valid_boxes=sum(r['visually_passed_boxes'] for r in rows),first_pass_valid_box_images=sum(r['image_decision']=='source_bbox_first_pass' for r in rows),
            unlabelled_candidate_images=sum(r['image_decision']=='unlabelled_candidate_pass' for r in rows),
            held_images=sum(r['image_decision'].startswith('hold') for r in rows),
            exact_duplicate_images=sum(bool(r.get('duplicate_of')) for r in rows),
            phash_near_duplicate_images=sum(bool(r.get('near_duplicates_phash_le4')) for r in rows),
            same_scene_review_images=sum(bool(r.get('scene_group')) for r in rows),
            corrupt_images=sum(not r['decode_ok'] for r in rows),training_approved_objects=0))
    (ROUND/'class_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (ROUND/'class_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    inventory=ROOT/'data/bread20_preparation/class_inventory.csv'
    backup=ROUND/'metadata/class_inventory_before.csv'
    if not backup.exists():backup.write_bytes(inventory.read_bytes())
    with inventory.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);old_fields=reader.fieldnames;old_rows=list(reader)
    additions=['sample_round','sample_downloaded_images','sample_source_label_images','sample_coordinate_valid_boxes','sample_first_pass_valid_boxes','sample_unlabelled_candidate_images','sample_held_images','sample_same_scene_images','sample_training_approved']
    fields=list(old_fields)+[x for x in additions if x not in old_fields]
    by_id={r['class_id']:r for r in summary}
    for row in old_rows:
        cid=int(row['class_id'])
        if cid not in by_id:continue
        s=by_id[cid];row.update(dict(sample_round='20261116_fiveclass_v1',sample_downloaded_images=s['downloaded_images'],sample_source_label_images=s['source_label_images'],sample_coordinate_valid_boxes=s['coordinate_valid_boxes'],sample_first_pass_valid_boxes=s['first_pass_valid_boxes'],sample_unlabelled_candidate_images=s['unlabelled_candidate_images'],sample_held_images=s['held_images'],sample_same_scene_images=s['same_scene_review_images'],sample_training_approved='no'))
    with inventory.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(old_rows)
    credits=['# Attribution and transformations','', 'Per-file source license applies. Original files remain unchanged. Review sheets resize/layout the images; existing Open Images boxes were converted from normalized xyxy to YOLO xywh and overlaid. No box was generated for unlabelled Commons photos.','']
    for row in reviewed:
        credits += [f'## {row["sample_id"]}',f'- Source: {row["source_url"]}',f'- Author as supplied: {row["author"]}',f'- License: {row["license"]} {row.get("license_url", "")}',f'- Revision: {row["source_version"]}',f'- SHA-256: `{row["sha256"]}`',f'- Metadata: `{row["metadata_path"]}`','']
    (ROUND/'ATTRIBUTION.md').write_text('\n'.join(credits),encoding='utf-8')
    esc=html.escape
    content=['<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>신규 빵 5종 샘플 검수</title><style>body{font:15px/1.7 system-ui,sans-serif;margin:32px;background:#f7f8f5;color:#243b30}article{background:white;border:1px solid #dce6df;border-radius:12px;padding:20px;margin:20px 0}img{max-width:100%;max-height:520px;object-fit:contain}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}.tag{color:#967028}a{color:#148963}table{border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style><h1>신규 빵 5종 · 실제 확보 및 1차 검수</h1><p>학습 승인 전 후보 자료입니다. 박스가 없는 사진은 미라벨이며 가상의 박스를 표시하지 않았습니다. 모든 원본·문제 샘플을 보존했습니다.</p><p><a href="ATTRIBUTION.md">파일별 출처·저자·라이선스·변환 기록</a> · <a href="sample_review.csv">개별 검수표</a></p>']
    for cid,name in TARGETS.items():
        content.append(f'<h2>{cid} · {name}</h2>')
        rows=[r for r in reviewed if r['target_class_id']==cid]
        if not rows:content.append('<p>실제 확보 0장. Roboflow 인증 부족 / Commons 요청 제한으로 미완료.</p>');continue
        for row in rows:
            original=(ROOT/row['image_path']).relative_to(ROUND).as_posix()
            content.append(f'<article><h3>{esc(row["sample_id"])}</h3><p class="tag">{esc(row["image_decision"])}</p><div class="pair"><div><p>다운로드 이미지</p><img src="{esc(original)}" alt="다운로드한 후보 사진"></div>')
            if row.get('boxes'):content.append(f'<div><p>원본 제공 박스 · 1차 검수 결과</p><img src="visualizations/{esc(row["sample_id"])}_annotated.png" alt="제공 라벨을 시각화한 사진"></div>')
            else:content.append('<div><p>미라벨 · 바운딩 박스 없음</p><p>실제 라벨이 없으므로 박스를 임의로 만들지 않았습니다.</p></div>')
            content.append(f'</div><p>{esc(row["note"])}</p><p><a href="{esc(row["source_url"])}">출처</a> · {esc(row["author"])} · {esc(row["license"])}</p></article>')
    content.append('</html>');(ROUND/'review_gallery.html').write_text(''.join(content),encoding='utf-8')
    before=json.loads((ROUND/'protected_before.json').read_text(encoding='utf-8'))
    protection={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==digest for p,digest in before.items()}
    (ROUND/'protection_check.json').write_text(json.dumps(protection,indent=2),encoding='utf-8')
    assert all(protection.values())
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
