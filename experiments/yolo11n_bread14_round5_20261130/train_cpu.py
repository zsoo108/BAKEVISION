"""Run local CPU YOLO11n and save a checkpoint and RSS measurements for each arm."""
import argparse
import json
import os
import threading
import time
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['YOLO_CONFIG_DIR']=str(OUT/'ultralytics_config')
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='3'

import psutil
import torch
from ultralytics import YOLO, settings

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('variant',choices=['single','mosaic','paste','multi'])
    cli.add_argument('--epochs',type=int,default=5)
    cli.add_argument('--size',type=int,default=416)
    cli.add_argument('--freeze',type=int,default=10)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    settings.update({'sync':False,'tensorboard':False,'wandb':False,'mlflow':False})
    name=f'{args.variant}_s{args.size}_f{args.freeze}_e{args.epochs}'
    dest=OUT/'runs'/name
    weights=dest/'weights/last.pt'
    initial=ROOT/'models/best.pt'
    if args.resume and not weights.is_file():
        raise FileNotFoundError(weights)
    if dest.exists() and not args.resume:
        raise FileExistsError(dest)
    model=YOLO(str(weights if args.resume else initial))
    process=psutil.Process()
    stop=threading.Event()
    peak=[process.memory_info().rss]
    def sample():
        while not stop.wait(.10):
            peak[0]=max(peak[0],process.memory_info().rss)
    thread=threading.Thread(target=sample,daemon=True)
    thread.start()
    completed=[]
    started=[0.]
    def begin(trainer):
        started[0]=time.perf_counter()
    def end(trainer):
        if trainer.epoch >= trainer.epochs:
            return
        row=dict(epoch=trainer.epoch+1,seconds=time.perf_counter()-started[0],peak_rss_mib=peak[0]/2**20)
        completed.append(row)
        (dest/'timings.jsonl').open('a',encoding='utf8').write(json.dumps(row)+'\n')
        print('CPU_STATS',row,flush=True)
    model.add_callback('on_train_epoch_start',begin)
    model.add_callback('on_fit_epoch_end',end)
    try:
        if args.resume:
            model.train(resume=True,device='cpu',workers=0)
        else:
            model.train(data=str(OUT/f'{args.variant}.yaml'),device='cpu',epochs=args.epochs,
                        imgsz=args.size,batch=4,workers=0,cache=False,project=str(OUT/'runs'),name=name,
                        freeze=args.freeze,seed=42,deterministic=True,amp=False,pretrained=True,
                        optimizer='AdamW',lr0=.002,nbs=16,patience=0,plots=False,save_period=1,
                        mosaic=1. if args.variant=='mosaic' else 0.,close_mosaic=0,
                        translate=.08,scale=.15,fliplr=.5,flipud=0.,degrees=8.,
                        hsv_h=.015,hsv_s=.24,hsv_v=.25,erasing=0.,mixup=0.,copy_paste=0.)
    finally:
        stop.set()
        thread.join()
        if dest.exists():
            (dest/'process.json').write_text(json.dumps(dict(peak_rss_mib=peak[0]/2**20,epochs_this_run=completed),indent=2))
if __name__=='__main__':
    main()

