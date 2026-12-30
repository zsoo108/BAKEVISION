from pathlib import Path
import ast
import hashlib
import json
from PIL import Image,ImageDraw

root=Path(__file__).resolve().parent
info=json.loads((root/'preflight.json').read_text(encoding='utf-8'))
archive="BAKEVISION_YOLO26n_dense_trays_300_inputs.zip"
model="yolo26n_best.pt"
guide=f"""# BAKEVISION YOLO26n 밀집 트레이 파일럿

Colab에서 GPU 런타임을 선택합니다. Drive의 MyDrive/BAKEVISION/에 {archive}와 기존 {model}를 업로드합니다. 셀을 위에서부터 실행하면 데이터와 모델 SHA-256 및 이미지·라벨 목록을 검사합니다.

Train은 실사 1,179장과 검수 합성 {info['synthetic_approved']}장, Valid는 기존 실사 257장입니다. 평가 이미지는 학습 ZIP에 없습니다. 준비 셀 통과 후 실행 셀의 RUN_TRAINING 값을 True로 바꾸면 5에폭 파일럿이 시작됩니다.
"""
setup="""import os
from pathlib import Path
from google.colab import drive
import torch

drive.mount('/content/drive')
drive_root = Path('/content/drive/MyDrive/BAKEVISION')
os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'
assert torch.cuda.is_available(), 'Colab 런타임에서 GPU를 선택하고 다시 실행하세요.'
print(torch.__version__, torch.cuda.get_device_name(0))
"""
prep=f"""import hashlib
import json
import tempfile
from zipfile import ZipFile
from pathlib import PurePosixPath
import yaml

bundle = drive_root / {archive!r}
checkpoint = drive_root / {model!r}
for path, expected in ((bundle, {info['zip_sha256']!r}), (checkpoint, {info['model_sha256']!r})):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('rb') as handle:
        assert hashlib.file_digest(handle, 'sha256').hexdigest() == expected, f'SHA-256 불일치: {{path.name}}'
stage = Path(tempfile.mkdtemp(prefix='bakevision-dense-', dir='/content'))
with ZipFile(bundle) as z:
    assert z.testzip() is None
    names = z.namelist()
    assert len(names) == len(set(names))
    for split, expected in {info['images']!r}.items():
        images = {{Path(p).stem for p in names if p.startswith(split+'/images/')}}
        labels = {{Path(p).stem for p in names if p.startswith(split+'/labels/')}}
        assert images == labels and len(images) == expected, (split, len(images), len(labels))
    assert all(not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts for p in names)
    z.extractall(stage)

cfg = yaml.safe_load((stage/'data.yaml').read_text(encoding='utf-8'))
cfg['path'] = str(stage)
expected_names = cfg['names']
(stage/'data.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
print(stage, json.loads((stage/'preflight.json').read_text(encoding='utf-8'))['images'])
"""
train="""from datetime import datetime, timezone
from ultralytics import YOLO, settings

RUN_TRAINING = False
if RUN_TRAINING:
    settings.update({'sync': False})
    base_model = YOLO(str(checkpoint))
    assert base_model.names == expected_names
    run_id = datetime.now(timezone.utc).strftime('dense_pilot_%Y%m%d_%H%M%S_%f')
    training = base_model.train(
        data=str(stage/'data.yaml'), epochs=5, imgsz=640, batch=4,
        device=0, optimizer='AdamW', lr0=0.0003, seed=42, amp=False,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, patience=0, save_period=1,
        project=str(drive_root/'yolo26_dense_tray_experiments'),
        name=run_id, exist_ok=False,
    )
    print('Pilot outputs:', base_model.trainer.save_dir)
else:
    print('Preflight complete. RUN_TRAINING is False.')
"""
metric="""## 파일럿 이후 비교

같은 독립 실사 사진과 정답을 유지하고 기준 체크포인트와 파일럿 best.pt를 동일한 추론 조건으로 비교합니다. 개별 위치 IoU 0.5, 위치와 클래스 동시 일치, 병합·중복·미탐, 품목별 수량 차이를 기록합니다. 기존 밀집 실사 1장의 결과는 사례 평가로 해석합니다.
"""
def cell(source,kind):
    body=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=="code":
        if not source.startswith("%"):
            ast.parse(source)
        body.update(execution_count=None,outputs=[])
    return body

notebook={"nbformat":4,"nbformat_minor":4,
          "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
          "cells":[cell(guide,"markdown"),cell(setup,"code"),
                   cell("%pip install -q ultralytics==8.4.211\n","code"),
                   cell(prep,"code"),cell(train,"code"),cell(metric,"markdown")]}
with (root/"BAKEVISION_dense_tray_pilot.ipynb").open("x",encoding="utf-8") as f:
    json.dump(notebook,f,indent=2,ensure_ascii=False)

from generate import annotate
manifest={r["image"]:r for r in json.loads((root/'manifest.json').read_text(encoding='utf-8'))["images"]}
examples=[25,33,44,66,119,199,243,285]
sheet=Image.new("RGB",(1060,4*409),"#f3f3f3")
draw=ImageDraw.Draw(sheet)
for i,n in enumerate(examples):
    name=f'dense_tray_{n:03d}.jpg'
    row=manifest[name]
    with Image.open(root/'images'/name) as im:
        result=annotate(im,row).resize((510,383),Image.Resampling.LANCZOS)
    x,y=i%2*530+10,i//2*409+4
    sheet.paste(result,(x,y))
    draw.text((x,y+385),f'{n:03d}  |  {row["pair"]} / {row["mode"]}  |  {len(row["objects"])} boxes',fill='#222222')
sheet.save(root/'review'/'representative.jpg',quality=90)

