"""Run frozen Grounding DINO once per real tray and share its boxes across methods."""
import os
import time
from math import ceil, floor

import numpy as np

from features import Encoder, OUT, ROOT, box_pixels, crop, digest, read, save


def records():
    reviews = read(ROOT/'data/real_tray_workspace_v1/reviews.json')['reviews']
    result=[]
    for sid, review in reviews.items():
        assert review['status']=='fit' and all(review['checks'].get(k) for k in
            ('image_seen','class_correct','objects_complete','rights_checked','scene_checked'))
        source=review['source_record']
        image=crop({'path':source['image_path']})
        result.append(dict(id=sid,path=source['image_path'],sha256=source['sha256'],
            license=source['license'],source_url=source['source_url'],group=source['scene_group'],
            truth=[dict(class_id=b['class_id'],box=box_pixels([b[k] for k in ('x','y','w','h')],*image.size))
                   for b in review['boxes']],ignore=[]))
    public_dir=ROOT/'experiments/bplusplus_public_eval'
    for row in read(public_dir/'evaluation_manifest.json')['samples']:
        result.append(dict(id=row['image_id'],path=(public_dir/row['path']).relative_to(ROOT).as_posix(),
            sha256=row['sha256'],license=row['license'],source_url=row['original_landing_url'],group=row['group'],
            truth=[dict(class_id=b['class_id'],box=b['xyxy']) for b in row['objects']],
            ignore=[b['xyxy'] for b in row['ignore_objects']]))
    return result


def main():
    os.environ['HF_HUB_OFFLINE']='1'
    encoder=Encoder(3)
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from torchvision.ops import nms
    from backend.services.dino_clip import CONFIG, filter_detection_boxes

    dino_path=ROOT/'models/dino-clip/dino'
    processor=AutoProcessor.from_pretrained(dino_path,local_files_only=True)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(
        dino_path,local_files_only=True,use_safetensors=True).eval().requires_grad_(False).to('cpu')
    destination=OUT/'tray_reference_crops'
    destination.mkdir(exist_ok=True)
    data, vectors=[],[]
    source_hashes={r['sha256'] for r in read(ROOT/'artifacts/rtdetr_bread_dataset_v1/real_manifest.json')}
    source_hashes.update(r['sha256'] for r in read(OUT/'extras.json'))
    for row in records():
        assert digest(ROOT/row['path']) == row['sha256'] and row['sha256'] not in source_hashes
        image=crop(row)
        for i,b in enumerate(row['truth']):
            x1,y1,x2,y2=b['box']
            image.crop((floor(x1),floor(y1),ceil(x2),ceil(y2))).save(destination/f"{row['id']}_{i}_{b['class_id']}.jpg",quality=92)
        t0=time.perf_counter()
        with encoder.torch.inference_mode():
            inputs=processor(images=image,text=CONFIG['dino_prompt'],return_tensors='pt')
            found=processor.post_process_grounded_object_detection(model(**inputs),inputs.input_ids,
                box_threshold=CONFIG['box_threshold'],text_threshold=CONFIG['text_threshold'],
                target_sizes=[(image.height,image.width)])[0]
            stages={'dino_after_thresholds':len(found['boxes'])}
            boxes,scores=filter_detection_boxes(found['boxes'],found['scores'],image.width,image.height,nms,
                counts=stages,config=CONFIG)
        dino=time.perf_counter()-t0
        t0=time.perf_counter()
        cropped=[image.crop((floor(x1),floor(y1),ceil(x2),ceil(y2))) for x1,y1,x2,y2 in boxes.tolist()]
        features=encoder.images(cropped) if cropped else np.empty((0,encoder.text.shape[1]),np.float32)
        row.update(boxes=boxes.tolist(),scores=scores.tolist(),stages=stages,dino_seconds=dino,
                   clip_seconds=time.perf_counter()-t0,feature_start=sum(len(x) for x in vectors))
        vectors.append(features)
        data.append(row)
        print(row['id'],len(row['truth']),len(boxes),round(dino,2),flush=True)
    np.savez_compressed(OUT/'tray_embeddings.npz',X=np.concatenate(vectors),clip_text=encoder.text)
    save(OUT/'tray_detections.json',data)


if __name__ == '__main__':
    main()
