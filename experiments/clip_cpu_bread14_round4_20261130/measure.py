"""Measure existing DINO and CLIP weights at alternate input resolutions on CPU."""
import argparse
import os
import sys
import time
from pathlib import Path

OUT=Path(__file__).resolve().parent
R3=OUT.with_name('clip_cpu_bread14_round3_20261130')
sys.path.insert(0,str(R3))
from common import ROOT, Encoder, read, save, test_scenes, validation_scenes
from detect import BACKGROUND, estimate, key
import numpy as np

CONFIGS=[('individual',t,n,.20) for t,n in ((.22,.40),(.25,.40),(.28,.40),(.25,.35))]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['validation','test'])
    stage=parser.parse_args().stage
    encoder=Encoder(3)
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    detector_path=ROOT/'models/dino-clip/dino'
    core=AutoProcessor.from_pretrained(detector_path,local_files_only=True)
    detector=AutoModelForZeroShotObjectDetection.from_pretrained(detector_path,local_files_only=True,
                use_safetensors=True).eval().requires_grad_(False).to('cpu')
    tokens=encoder.processor(text=BACKGROUND,padding=True,return_tensors='pt')
    with encoder.torch.inference_mode():
        background=encoder.torch.nn.functional.normalize(encoder.model.get_text_features(**tokens),dim=-1).numpy()

    class Processor:
        def __init__(self, edge):
            self.edge=edge
        def __call__(self, **kwargs):
            kwargs['size']={'shortest_edge':self.edge,'longest_edge':round(self.edge*5/3)}
            return core(**kwargs)
        def post_process_grounded_object_detection(self,*args,**kwargs):
            return core.post_process_grounded_object_detection(*args,**kwargs)

    if stage=='validation':
        scenes=validation_scenes()
        edges=(480,384)
        configs=CONFIGS
    else:
        plan=read(OUT/'selection.json')
        scenes=test_scenes()
        edges=tuple(dict.fromkeys((600,plan['edge'])))
        configs=[('individual',.25,.40,.20),tuple(plan['geometry'])]
    dest=OUT/stage
    dest.mkdir(exist_ok=True)
    for row in scenes:
        p=dest/(row['id']+'.json')
        data=read(p) if p.exists() else {}
        # Interleave baseline and candidate order to limit warm-cache bias.
        order=edges if len(list(dest.glob('*.json')))%2==0 else tuple(reversed(edges))
        for edge in order:
            needed=[c for c in dict.fromkeys(configs) if f'{edge}/{key(c)}' not in data]
            if not needed:
                continue
            t=time.perf_counter()
            runs=estimate(Processor(edge),detector,encoder,row,needed,background)
            data.update({f'{edge}/{conf}':v for conf,v in runs.items()})
            save(p.with_suffix('.part'),data)
            p.with_suffix('.part').replace(p)
            print(stage,row['id'],edge,round(time.perf_counter()-t,2),flush=True)

if __name__=='__main__':
    main()
