import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

import yaml

PROJECT = Path.cwd()
OUT = PROJECT / "experiments/yolo26_real_finetune_pilot"
STAGE = PROJECT / "experiments/yolo26_capture_intake/staged_followup_1384"
WEIGHTS = PROJECT / "models/yolo26n_best.pt"
BASELINE = PROJECT / "experiments/yolo26_tray_eval_20261124/yolo26_serial.json"
EVAL = PROJECT / "experiments/bplusplus_public_eval"
PRIOR = PROJECT / "datasets/external_candidates/review_20261124/hold_refinement/dataset_v4"
ARCHIVE = "BAKEVISION_YOLO26n_real_finetune_1384.zip"

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def md(value):
    return {"cell_type": "markdown", "metadata": {}, "source": value.splitlines(keepends=True)}

def cell(value):
    compile(value, "<Colab cell>", "exec")
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": value.splitlines(keepends=True)}

def main():
    model_hash = digest(WEIGHTS)
    baseline = load(BASELINE)
    assert model_hash == baseline["checkpoint_sha256"][WEIGHTS.name]
    independent = load(EVAL / "evaluation_manifest.json")["samples"]
    assert digest(EVAL / "evaluation_manifest.json") == baseline["evaluation_manifest_sha256"]
    assert all(digest(EVAL / r["path"]) == r["sha256"] for r in independent)
    eval_hashes = {r["sha256"] for r in independent}
    review = load(STAGE / "preflight.json")
    assert (review["train_total"], review["val_total"], review["test_staged"]) == (1384, 257, False)
    assert review["added_train_by_kind"] == {"multi_instance": 3, "single_crop": 2}
    additions = load(STAGE / "capture_sources.json")
    published = load(PRIOR / "annotations.coco.json")
    sources = {r["sha256"]:r for r in published["images"]}
    expected_classes = {r["id"]:r["name"] for r in published["categories"]}
    local_config = yaml.safe_load((STAGE / "data.yaml").read_text(encoding="utf-8"))
    assert local_config["names"] == expected_classes
    assert len(additions) == len(sources) == 5
    for row in additions:
        source = sources[row["sha256"]]
        assert row["capture_group"] == source["session_group"]
        url = source.get("flickr_url", source.get("source_url", ""))
        assert all(url != target["original_landing_url"] for target in independent)
        assert all(row["capture_group"].lower() not in target["original_landing_url"].lower().split("/")
                   for target in independent)
        assert digest(STAGE / "train/images" / row["file"]) == row["sha256"]
        assert (STAGE / "train/labels" / Path(row["file"]).with_suffix(".txt").name).read_bytes() == (
            PRIOR / "labels/train" / Path(source["file_name"]).with_suffix(".txt").name).read_bytes()
        row["source_url"] = url
    seen = set()
    paths = []
    for split, expected in (("train", 1384), ("val", 257)):
        images = sorted((STAGE / split / "images").iterdir())
        labels = sorted((STAGE / split / "labels").glob("*.txt"))
        assert len(images) == len(labels) == expected
        assert {f.stem for f in images} == {f.stem for f in labels}
        for file in images:
            checksum = digest(file)
            assert checksum not in seen | eval_hashes
            seen.add(checksum)
        paths.extend(images + labels)
    with zipfile.ZipFile(OUT / ARCHIVE, "x", compression=zipfile.ZIP_STORED) as archive:
        for file in paths:
            archive.write(file, file.relative_to(STAGE).as_posix())
        archive.writestr("capture_sources.json", json.dumps(additions, indent=2))
        archive.writestr("preflight.json", json.dumps(review, indent=2))
        archive.writestr("retained_sources.csv", (PRIOR / "retained_sources.csv").read_bytes())
        archive.writestr("new_sources.csv", (PRIOR / "new_sources.csv").read_bytes())
        archive.writestr("data.yaml", yaml.safe_dump({**local_config, "path": "."}, sort_keys=False))
    with zipfile.ZipFile(OUT / ARCHIVE) as archive:
        assert len(archive.namelist()) == 3287 and archive.testzip() is None
    run = {
        "epochs": 5, "imgsz": 640, "batch": 8, "seed": 42, "device": 0,
        "optimizer": "AdamW", "lr0": 0.0003, "lrf": 0.1, "patience": 0,
        "resume": False, "pretrained": True, "amp": False, "deterministic": True,
        "workers": 2, "plots": True, "cache": False, "val": True,
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
        "erasing": 0.0, "fliplr": 0.0, "translate": 0.0, "scale": 0.0,
    }
    config = {"input_model": WEIGHTS.name, "model_sha256": model_hash, "input_data": ARCHIVE,
              "data_sha256": digest(OUT / ARCHIVE), "names": expected_classes, "settings": run,
              "valid": 257, "train": 1384, "evaluation_hashes": sorted(eval_hashes),
              "ultralytics": baseline["versions"]["ultralytics"]}
    (OUT / "pilot_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    cells = [md("""# BAKEVISION YOLO26n 실사 보강 파일럿
Google Drive의 MyDrive/BAKEVISION/yolo26_real_finetune/inputs에 데이터 ZIP과 기존 로컬 yolo26n_best.pt를 올립니다. GPU 런타임을 선택한 뒤 사전 점검 셀을 실행합니다. 마지막 셀의 RUN_TRAINING 값은 기본 False입니다. 기존 독립 실사 테스트는 별도 평가 스크립트에서 사용합니다.
"""), cell("""from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile, zipfile
from datetime import datetime, timezone
from google.colab import drive

drive.mount('/content/drive')
base = Path('/content/drive/MyDrive/BAKEVISION/yolo26_real_finetune')
inputs = base / 'inputs'
"""+f"config = {config!r}\n"+"""os.environ['YOLO_CONFIG_DIR'] = tempfile.mkdtemp(prefix='bakevision-yolo-')

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

weights = (inputs / config['input_model']).resolve(strict=True)
archive = (inputs / config['input_data']).resolve(strict=True)
assert sha(weights) == config['model_sha256'], 'Wrong YOLO26n checkpoint'
assert sha(archive) == config['data_sha256'], 'Wrong data archive'
print('Input SHA-256 checks passed')
"""), cell("""import torch
assert torch.cuda.is_available(), 'Choose a GPU runtime before training'
print(torch.__version__, torch.cuda.get_device_name(0))
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                'ultralytics==' + config['ultralytics']], check=True)
import ultralytics
from ultralytics import YOLO, settings
import yaml
settings.update({'sync': False})
assert ultralytics.__version__ == config['ultralytics']
weights_copy = Path(tempfile.mkdtemp(prefix='bakevision-weights-')) / weights.name
import shutil
shutil.copyfile(weights, weights_copy)
model = YOLO(str(weights_copy), task='detect')
assert model.names == config['names']
assert model.model.yaml['yaml_file'] == 'yolo26n.yaml'
assert model.model.end2end is False, 'Unexpected detector head mode'
model.model.yaml['end2end'] = False
"""), cell("""dataset = Path(tempfile.mkdtemp(prefix='bakevision-data-'))
with zipfile.ZipFile(archive) as data:
    # Only the frozen, hash-verified package is accepted.
    assert data.testzip() is None
    data.extractall(dataset)
for split, size in [('train',config['train']), ('val',config['valid'])]:
    images = list((dataset / split / 'images').iterdir())
    labels = list((dataset / split / 'labels').glob('*.txt'))
    assert len(images) == len(labels) == size
    assert {p.stem for p in images} == {p.stem for p in labels}
    assert set(config['evaluation_hashes']).isdisjoint(sha(p) for p in images)
assert not (dataset / 'test').exists()
data_yaml = dataset / 'data.yaml'
data_cfg = yaml.safe_load(data_yaml.read_text())
assert data_cfg['names'] == config['names']
data_cfg['path'] = str(dataset)
data_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False))
print('Verified 1384 training and 257 validation images')
"""), cell("""RUN_TRAINING = False
if RUN_TRAINING:
    run_root = base / 'runs'
    run_root.mkdir(parents=True, exist_ok=True)
    run_name = 'yolo26n_real5_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    run_path = run_root / run_name
    run_path.mkdir(exist_ok=False)
    (run_path / 'pilot_config.json').write_text(json.dumps(config, indent=2))
    model.train(data=str(data_yaml), project=str(run_root), name=run_name, exist_ok=True,
                **config['settings'])
    new_weights = run_path / 'weights/best.pt'
    assert new_weights.is_file() and sha(weights) == config['model_sha256']
    detector = YOLO(str(new_weights), task='detect')
    assert detector.names == config['names'] and detector.model.end2end is False
    print('Save this checkpoint for the frozen evaluation:', new_weights)
else:
    print('Preflight only. Set RUN_TRAINING = True to start the five-epoch pilot.')
""")]
    notebook = {"cells":cells,"metadata":{"accelerator":"GPU","kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                "nbformat":4,"nbformat_minor":4}
    (OUT / "BAKEVISION_YOLO26n_real_finetune.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Verified archive and compiled",sum(c["cell_type"]=="code" for c in cells),"notebook cells",config["data_sha256"])

if __name__ == "__main__":
    main()

