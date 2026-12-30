"""Read-only project inputs for the CPU experiment."""
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
R1 = OUT.with_name('clip_cpu_bread20_20261130')
R2 = OUT.with_name('clip_cpu_bread20_round2_20261130')
INTAKE = ROOT / 'data/bread20_intake_20261130'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '3'
sys.path.insert(0, str(R1))
from features import Encoder, crop, digest, read, save

IDS = (0,1,2,3,4,5,6,7,8,11,12,13,17,19)
EXCLUDED = (9,10,14,15,16,18)
UNKNOWN = -1

def intake():
    return {row['id']:row for row in read(INTAKE/'intake_manifest.json')}

def scene(row, annotations, group):
    box, ignored = annotations['boxes_xyxy'], annotations['ignore_xyxy']
    if digest(ROOT/row['saved_path']) != row['sha256']:
        raise ValueError(f"Image changed: {row['id']}")
    return dict(id=row['id'], path=row['saved_path'], sha256=row['sha256'], group=group,
                scope=annotations['scope'], ignore=ignored, truth=[
                    dict(class_id=annotations['class_id'], box=b) for b in box])

def validation_scenes():
    images = intake()
    return [scene(images[key], value, 'tray_validation')
            for key,value in read(OUT/'validation_boxes.json').items()]

def test_scenes():
    images = intake()
    older = [{k:row[k] for k in ('id','path','sha256','truth','ignore')} |
             dict(group='old_test',scope='target_only' if row['ignore'] else 'full_visible_tray')
             for row in read(R1/'tray_detections.json')]
    newer = [scene(images[key], value, 'new_test')
             for key,value in read(INTAKE/'holdout_annotations.json').items()]
    return older+newer
