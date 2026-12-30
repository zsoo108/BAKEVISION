"""Measure CPU detection, crop embeddings and background scores on fixed round-one trays."""
import argparse
import os
import sys
import time
from math import ceil, floor
from pathlib import Path
from threading import Event, Thread

import numpy as np
import psutil

OUT = Path(__file__).resolve().parent
BASE = OUT.with_name('clip_cpu_bread20_20261130')
sys.path.insert(0, str(BASE))
from features import Encoder, ROOT, crop, digest, save
from tray_features import records

BACKGROUND = ['an empty bakery tray', 'a metal wire cooling rack', 'a white plate',
              'tongs or a kitchen utensil', 'a hand', 'a paper bakery liner',
              'a plastic bag or food packaging', 'a tabletop or counter']
PROMPTS = {
    'baseline': None,
    'individual': 'bakery bread. individual bread roll. individual pastry. croissant. bagel. muffin. bun. doughnut. pretzel. egg tart. cinnamon roll.',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smaller-input',action='store_true')
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    process = psutil.Process()
    done = Event()
    peak = [process.memory_info().rss]

    def sample():
        while not done.wait(0.1):
            peak[0] = max(peak[0], process.memory_info().rss)

    watcher = Thread(target=sample, daemon=True)
    watcher.start()
    try:
        start = time.perf_counter()
        encoder = Encoder(3)
        torch = encoder.torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from torchvision.ops import nms
        from backend.services.dino_clip import CONFIG, filter_detection_boxes

        dino_path = ROOT / 'models/dino-clip/dino'
        processor = AutoProcessor.from_pretrained(dino_path, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            dino_path, local_files_only=True, use_safetensors=True).eval().requires_grad_(False).to('cpu')
        tokens = encoder.processor(text=BACKGROUND, padding=True, return_tensors='pt')
        with torch.inference_mode():
            background = torch.nn.functional.normalize(encoder.model.get_text_features(**tokens), dim=-1).numpy()
        load_seconds = time.perf_counter() - start

        for row in records():
            assert digest(ROOT / row['path']) == row['sha256']
            start = time.perf_counter()
            image = crop(row)
            decode_seconds = time.perf_counter() - start
            runs = []
            prompts = {'individual_600px':PROMPTS['individual']} if args.smaller_input else PROMPTS
            image_options = {'size':{'shortest_edge':600,'longest_edge':1000}} if args.smaller_input else {}
            settings = ((.25,.25,.40),) if args.smaller_input else (
                (.20,.20,.40),(.15,.20,.40),(.25,.25,.40),(.20,.20,.30),(.20,.20,.55))
            for prompt_name, prompt in prompts.items():
                start = time.perf_counter()
                inputs = processor(images=image,text=prompt or CONFIG['dino_prompt'],return_tensors='pt',**image_options)
                with torch.inference_mode():
                    predictions = model(**inputs)
                core_seconds = time.perf_counter() - start
                for box_threshold, text_threshold, nms_iou in settings:
                    start = time.perf_counter()
                    found = processor.post_process_grounded_object_detection(
                        predictions, inputs.input_ids, box_threshold=box_threshold, text_threshold=text_threshold,
                        target_sizes=[(image.height, image.width)])[0]
                    stages = {'dino_after_thresholds': len(found['boxes'])}
                    boxes, scores = filter_detection_boxes(found['boxes'], found['scores'], image.width, image.height,
                        nms, counts=stages, config={**CONFIG, 'nms_iou': nms_iou})
                    dino_seconds = core_seconds + time.perf_counter() - start
                    start = time.perf_counter()
                    crops = [image.crop((floor(x1), floor(y1), ceil(x2), ceil(y2)))
                             for x1, y1, x2, y2 in boxes.tolist()]
                    features = np.concatenate([encoder.images(crops[i:i+8]) for i in range(0,len(crops),8)]
                                              ) if crops else np.empty((0,512), np.float32)
                    clip_seconds = time.perf_counter() - start
                    runs.append(dict(prompt=prompt_name, box_threshold=box_threshold, text_threshold=text_threshold,
                        nms_iou=nms_iou, boxes=boxes.tolist(), scores=scores.tolist(), stages=stages,
                        dino_seconds=dino_seconds, clip_seconds=clip_seconds, X=features.tolist(),
                        background=(features@background.T).tolist()))
                print(row['id'], prompt_name, round(core_seconds, 2), flush=True)
            prefix = 'smaller_' if args.smaller_input else ''
            save(OUT / (prefix + row['id'] + '.json'), dict(**row, decode_seconds=decode_seconds, runs=runs))
        save(OUT / (prefix + 'timing.json'), dict(
            cpu_threads=3, cpu_logical=psutil.cpu_count(), machine_ram_bytes=psutil.virtual_memory().total,
            sampled_peak_rss_bytes=max(peak[0], process.memory_info().rss), model_setup_seconds=load_seconds,
            clip_batch=8, memory_sample_interval_seconds=.1))
    finally:
        done.set()
        watcher.join()


if __name__ == '__main__':
    main()
