"""Check data and R18 class-head initialization without training or saving a model."""
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

OUT = Path('artifacts/rtdetr_bread_dataset_v1')


def main():
    config=json.loads((OUT/'training_config.json').read_text(encoding='utf-8'))
    root=Path(config['dataset_root'])
    checkpoint=Path(config['checkpoint'])
    with (checkpoint/'model.safetensors').open('rb') as weights:
        assert hashlib.file_digest(weights,'sha256').hexdigest()==config['checkpoint_sha256']
    labels={int(i):name for i,name in config['id2label'].items()}
    assert set(labels)==set(range(8))
    torch.manual_seed(config['seed'])
    processor=RTDetrImageProcessor.from_pretrained(checkpoint,local_files_only=True)
    model,loading=RTDetrForObjectDetection.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, num_labels=config['num_labels'],
        id2label=labels, label2id={v:k for k,v in labels.items()}, ignore_mismatched_sizes=True,
        disable_custom_kernels=True, output_loading_info=True)
    assert model.config.num_labels==8 and model.config.id2label==labels
    assert not loading['unexpected_keys'] and not loading['error_msgs']
    cases=[]
    for split,filename in config['annotations'].items():
        dataset=json.loads((root/filename).read_text(encoding='utf-8'))
        assert {c['id']:c['name'] for c in dataset['categories']}==labels
        origins=['real_single','synthetic_tray','synthetic_background'] if split=='train' else ['real_single']
        for origin in origins:
            record=next(im for im in dataset['images'] if im['origin']==origin)
            annotations=[a for a in dataset['annotations'] if a['image_id']==record['id']]
            with Image.open(root/record['file_name']) as source:
                encoded=processor(images=source.convert('RGB'),
                                  annotations={'image_id':record['id'],'annotations':annotations},return_tensors='pt')
            target=encoded['labels'][0]
            assert target['class_labels'].tolist()==[a['category_id'] for a in annotations]
            assert tuple(encoded['pixel_values'].shape[-2:])==tuple(config['image_size'])
            assert tuple(target['boxes'].shape)==(len(annotations),4)
            cases.append(dict(split=split,origin=origin,annotations=len(annotations)))
    (OUT/'training_preflight.json').write_text(json.dumps(dict(num_labels=8,cases=cases,
        reinitialized=loading['mismatched_keys'],missing=loading['missing_keys'],trained=False),indent=2), encoding='utf-8')
    print('R18 class head and 5 COCO processor cases checked; no training')


if __name__=='__main__':
    main()
