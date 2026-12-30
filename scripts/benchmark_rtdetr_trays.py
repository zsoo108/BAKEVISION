"""Compare pretrained RT-DETR boxes with the saved Grounding DINO CPU baseline."""
import argparse
import hashlib
import io
import json
import statistics
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps

from scripts.benchmark_pos_vision import evaluate


def box_coverage(predicted, truth):
    x1, y1, x2, y2 = truth
    a, b, c, d = predicted
    return max(0, min(x2, c)-max(x1, a))*max(0, min(y2, d)-max(y1, b))/((x2-x1)*(y2-y1))


def geometry(detections, truth):
    neutral = [dict(box=d['box'], class_id=0) for d in detections]
    scores = evaluate(neutral, [(box, 0) for box in truth])
    result = {key: scores[key] for key in ('actual', 'detected', 'matched', 'missed', 'false_boxes', 'matches')}
    result['merged_candidates'] = []
    for index, detection in enumerate(detections):
        covered = [i for i, box in enumerate(truth) if box_coverage(detection['box'], box) >= .5]
        if len(covered) >= 2:
            result['merged_candidates'].append(dict(prediction=index, truth=covered))
    return result


def overlay(content, truth, detections, path, engine):
    with Image.open(io.BytesIO(content)) as source:
        photo = ImageOps.exif_transpose(source).convert('RGB')
    w, h = photo.size
    sheet = Image.new('RGB', (w*2, h+34), '#171717')
    sheet.paste(photo, (0, 34))
    sheet.paste(photo, (w, 34))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), 'Ground truth', fill='white')
    draw.text((w+8, 10), engine, fill='white')
    for i, box in enumerate(truth, 1):
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1+34, x2, y2+34), outline='#48ff90', width=3)
        draw.text((x1+2, y1+34), str(i), fill='#48ff90', stroke_width=1, stroke_fill='black')
    for i, detection in enumerate(detections, 1):
        x1, y1, x2, y2 = detection['box']
        draw.rectangle((w+x1, y1+34, w+x2, y2+34), outline='#ffd069', width=3)
        label = f"{i} {detection.get('label', '')} {detection['confidence']:.2f}"
        draw.text((w+x1+2, y1+34), label, fill='white', stroke_width=1, stroke_fill='black')
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, help='Local pretrained PekingU/rtdetr_r18vd directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    previous = Path('artifacts/dino_clip_cpu_20261119')
    baseline = json.loads((previous/'vision_benchmark_dino20.json').read_text(encoding='utf-8'))
    profile = json.loads((previous/'dino_stage_profile.json').read_text(encoding='utf-8'))
    workspace = Path('data/real_tray_workspace_v1')
    reviews = json.loads((workspace/'reviews.json').read_text(encoding='utf-8'))['reviews']
    catalog = json.loads((workspace/'catalog_snapshot.json').read_text(encoding='utf-8'))['samples']
    inputs, dino_samples = {}, {}
    for sample in catalog:
        key = sample['id']
        if key not in baseline['samples']:
            continue
        stored = baseline['samples'][key]
        content = Path(sample['image_path']).read_bytes()
        if hashlib.sha256(content).hexdigest() != stored['sha256']:
            raise ValueError(f'Image mismatch: {key}')
        w, h = stored['size']
        truth = [[(b['x']-b['w']/2)*w, (b['y']-b['h']/2)*h, (b['x']+b['w']/2)*w, (b['y']+b['h']/2)*h]
                 for b in reviews[key]['boxes']]
        inputs[key] = (content, truth)
        detections = [{k: d[k] for k in ('box', 'confidence')} for d in stored['detections']]
        dino_samples[key] = dict(sha256=stored['sha256'], size=[w,h], detections=detections,
                                 geometry=geometry(detections, truth))
        overlay(content, truth, detections, args.output/f'dino_{key}.png', 'Grounding DINO')
    warm = []
    for row in profile['runs']:
        if row['threads'] != 4 or row['repeat'] == 0:
            continue
        stages = row['stages']
        warm.append(dict(id=row['id'], preprocess=stages['preprocess'],
                         inference=stages['dino_forward'], postprocess=stages['filter_nms']))
    dino = dict(samples=dino_samples, warm_detector_stages=warm,
                profile_inputs=[list(shape) for shape in sorted({tuple(r['input_shape']) for r in profile['runs']})],
                loading_seconds_joint_dino_clip=profile['initializations'][0]['seconds'],
                rss_mib_joint_dino_clip=profile['summary']['4']['max_observed_rss_mib'])
    (args.output/'dino_reference.json').write_text(json.dumps(dino, indent=2), encoding='utf-8')
    if args.checkpoint:
        run_rtdetr(args.checkpoint, args.output, inputs)


def run_rtdetr(checkpoint, output, inputs):
    import psutil
    import torch
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    if not all((checkpoint/name).is_file() for name in ('config.json','preprocessor_config.json','model.safetensors')):
        raise FileNotFoundError('Missing pretrained config, processor or safetensors weights')
    with (checkpoint/'model.safetensors').open('rb') as weights:
        weight_hash = hashlib.file_digest(weights, 'sha256').hexdigest()
    if weight_hash != 'fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093':
        raise ValueError('Weights do not match the published PekingU/rtdetr_r18vd SHA-256')
    torch.set_num_threads(4)
    start = perf_counter()
    processor = RTDetrImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = RTDetrForObjectDetection.from_pretrained(checkpoint, local_files_only=True,
                                                    use_safetensors=True, disable_custom_kernels=True).eval()
    load_seconds = perf_counter()-start
    process = psutil.Process()
    rss_loaded = process.memory_info().rss/1024**2
    rows, samples = [], {}
    with torch.inference_mode():
        for repeat in range(3):
            for key, (content, truth) in inputs.items():
                started = perf_counter()
                with Image.open(io.BytesIO(content)) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB')
                tensors = processor(images=image, return_tensors='pt')
                after_preprocess = perf_counter()
                prediction = model(**tensors)
                after_inference = perf_counter()
                result = processor.post_process_object_detection(
                    prediction, threshold=.25, target_sizes=[(image.height,image.width)])[0]
                boxes = result['boxes']
                boxes[:,0::2].clamp_(0, image.width)
                boxes[:,1::2].clamp_(0, image.height)
                detections = [dict(box=box, label=model.config.id2label[int(label)], confidence=float(score))
                              for box,label,score in zip(boxes.tolist(), result['labels'], result['scores'])
                              if box[2]>box[0] and box[3]>box[1]]
                ended = perf_counter()
                rows.append(dict(id=key, repeat=repeat, shape=list(tensors['pixel_values'].shape),
                                 preprocess=after_preprocess-started, inference=after_inference-after_preprocess,
                                 postprocess=ended-after_inference, total=ended-started,
                                 rss_mib=process.memory_info().rss/1024**2))
                if key not in samples:
                    samples[key] = dict(detections=detections, geometry=geometry(detections, truth),
                                        geometry_at_05=geometry([d for d in detections if d['confidence']>=.5], truth))
                    overlay(content, truth, detections, output/f'rtdetr_{key}.png','RT-DETR (COCO)')
    warm = [row for row in rows if row['repeat']]
    summary = {k: dict(mean=statistics.mean(row[k] for row in warm),
                       median=statistics.median(row[k] for row in warm), maximum=max(row[k] for row in warm))
               for k in ('preprocess','inference','postprocess','total','rss_mib')}
    record = dict(checkpoint='PekingU/rtdetr_r18vd@ac77a11', sha256=weight_hash,
                  torch=torch.__version__, threads=4, device='CPU', load_seconds=load_seconds,
                  rss_loaded_mib=rss_loaded, summary=summary, runs=rows, samples=samples)
    (output/'rtdetr_reference.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
