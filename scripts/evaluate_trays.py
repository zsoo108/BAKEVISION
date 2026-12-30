"""Explicit offline evaluation against a separately collected, YOLO-labelled test set.
No training. Existing weights are never overwritten. Output directory must be new.
"""
import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
import torch
import yaml
os.environ.setdefault('YOLO_AUTOINSTALL','false')
from ultralytics import YOLO


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--data',required=True,help='Independent tray dataset YAML; test/images and test/labels required')
    parser.add_argument('--output',required=True,help='New, dedicated evaluation directory')
    parser.add_argument('--confidence',type=float,default=.25)
    args=parser.parse_args()
    target=Path(args.output).resolve()
    if target.exists():raise FileExistsError('평가 출력 경로는 새 경로를 지정하세요.')
    cfg=yaml.safe_load(Path(args.data).read_text(encoding='utf-8'))
    if cfg.get('download'):raise ValueError('자동 다운로드 설정이 있는 YAML은 사용하지 않습니다.')
    if not cfg.get('test'):raise ValueError('독립 test 경로가 필요합니다.')
    root=Path(cfg.get('path',Path(args.data).resolve().parent))
    if not root.is_absolute():root=Path(args.data).resolve().parent/root
    image_dir=root/cfg['test']
    if image_dir.name!='images':raise ValueError('이 평가 도구는 test/images 폴더를 요구합니다.')
    images=sorted(p for p in image_dir.iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png'])
    if not images:raise ValueError('평가 이미지가 없습니다.')
    for image in images:
        if not (image_dir.parent/'labels'/f'{image.stem}.txt').is_file():raise ValueError(f'정답 라벨 없음: {image.name}')
    torch.set_num_threads(1)
    model=YOLO(args.model)
    if list(model.names.values())!=cfg['names']:raise ValueError('클래스 매핑이 다릅니다.')
    # Ultralytics otherwise writes labels.cache alongside the source labels.
    # This tool preserves source datasets, including cache files.
    import ultralytics.data.dataset as dataset_module
    dataset_module.save_dataset_cache_file=lambda *args,**kwargs: None
    base=Path(__file__).resolve().parents[1]
    with (base/'products.csv').open(encoding='utf-8-sig') as f:prices={int(r['class_id']):int(r['price']) for r in csv.DictReader(line for line in f if line.strip())}
    # Standard detection metrics use low confidence to construct PR curves.
    metrics=model.val(data=str(Path(args.data).resolve()),split='test',device='cpu',batch=1,
                      imgsz=640,workers=0,conf=.001,plots=False,project=str(target.parent),name=target.name,exist_ok=False)
    model.predict(str(images[0]),conf=args.confidence,device='cpu',verbose=False) # warmup
    rows=[]; absolute_by_class=Counter(); times=[]
    for image in images:
        truth=Counter(int(line.split()[0]) for line in (image_dir.parent/'labels'/f'{image.stem}.txt').read_text().splitlines() if line.strip())
        started=time.perf_counter()
        result=model.predict(str(image),conf=args.confidence,device='cpu',imgsz=640,verbose=False)[0]
        times.append(time.perf_counter()-started)
        pred=Counter(int(b.cls[0]) for b in result.boxes)
        for cid in range(8):absolute_by_class[cid]+=abs(truth[cid]-pred[cid])
        truth_amount=sum(prices[c]*n for c,n in truth.items());pred_amount=sum(prices[c]*n for c,n in pred.items())
        rows.append(dict(image=image.name,actual_counts=dict(truth),predicted_counts=dict(pred),
                         count_absolute_error=abs(sum(truth.values())-sum(pred.values())),
                         actual_amount=truth_amount,predicted_amount=pred_amount,amount_absolute_error=abs(truth_amount-pred_amount)))
    output=dict(model=str(Path(args.model).resolve()),data=str(Path(args.data).resolve()),
                confidence=args.confidence,images=len(images),detection_metrics=metrics.results_dict,
                per_class=[dict(class_id=int(cid),name=model.names[int(cid)],precision=float(metrics.box.p[i]),
                                recall=float(metrics.box.r[i]),map50=float(metrics.box.ap50[i]),map50_95=float(metrics.box.ap[i]))
                           for i,cid in enumerate(metrics.box.ap_class_index)],
                tray_count_mae=statistics.mean(r['count_absolute_error'] for r in rows),
                per_class_count_mae={model.names[c]:absolute_by_class[c]/len(images) for c in range(8)},
                amount_mae=statistics.mean(r['amount_absolute_error'] for r in rows),
                cpu_seconds_mean=statistics.mean(times),cpu_seconds_median=statistics.median(times),
                cpu_threads=1,rows=rows)
    (target/'tray_metrics.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(target/'tray_metrics.json')


if __name__=='__main__':main()
