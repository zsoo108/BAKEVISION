"""Cache CPU DINO inference and run the frozen detector on separate validation and test scenes."""
import argparse
import time
from math import ceil, floor
from threading import Event, Thread

from common import OUT, R2, ROOT, Encoder, crop, digest, read, save, test_scenes, validation_scenes
import numpy as np
import psutil

FOCUSED = 'individual bakery item. separate bread roll. bagel. croissant. custard bun. pizza bread. red bean bun. salt bread. streusel bun. loaf of white bread. chocolate muffin. pain au chocolat. cinnamon roll. melon pan. egg tart. soft pretzel.'
INDIVIDUAL = 'bakery bread. individual bread roll. individual pastry. croissant. bagel. muffin. bun. doughnut. pretzel. egg tart. cinnamon roll.'
BACKGROUND = ['empty tray','metal rack','white plate','kitchen utensil','hand','paper liner','plastic packaging','tabletop']

def geometries():
    for prompt in ('individual','focused14'):
        for threshold,nms,area in ((.18,.40,.20),(.22,.40,.20),(.25,.40,.20),(.22,.55,.20),(.22,.40,.13)):
            yield (prompt,threshold,nms,area)

def key(config):
    return '/'.join(map(str,config))

def legacy(row, config):
    if row['group']!='old_test':
        return None
    prefix = 'smaller_' if config[0]=='round2_600' else ''
    archive = read(R2/(prefix+row['id']+'.json'))
    assert archive['sha256']==row['sha256']
    if prefix:
        found=archive['runs'][0]
    else:
        found=next(r for r in archive['runs'] if r['prompt']=='baseline' and r['box_threshold']==.20
                   and r['text_threshold']==.20 and r['nms_iou']==.40)
    return {**found,'decode_seconds':archive['decode_seconds'],'timing_source':'previous identical inference'}

def estimate(processor, detector, encoder, row, configs, background_vectors):
    from backend.services.dino_clip import CONFIG, filter_detection_boxes
    from torchvision.ops import nms

    t0=time.perf_counter()
    assert digest(ROOT/row['path'])==row['sha256']
    image=crop(row)
    seconds=time.perf_counter()-t0
    by_prompt={}
    crop_features={}
    output={}
    for config in configs:
        previous=legacy(row,config) if config[0] in ('baseline','round2_600') else None
        if previous:
            output[key(config)]=previous
            continue
        prompt,threshold,nms_limit,max_area=config
        name='individual' if prompt=='round2_600' else prompt
        if name not in by_prompt:
            start=time.perf_counter()
            words={'baseline':CONFIG['dino_prompt'],'individual':INDIVIDUAL,'focused14':FOCUSED}[name]
            size={} if name=='baseline' else {'size':{'shortest_edge':600,'longest_edge':1000}}
            inputs=processor(images=image,text=words,return_tensors='pt',**size)
            with encoder.torch.inference_mode():
                result=detector(**inputs)
            by_prompt[name]=(inputs.input_ids,result,time.perf_counter()-start)
        input_ids,result,core=by_prompt[name]
        start=time.perf_counter()
        found=processor.post_process_grounded_object_detection(result,input_ids,box_threshold=threshold,
                 text_threshold=threshold,target_sizes=[(image.height,image.width)])[0]
        boxes,scores=filter_detection_boxes(found['boxes'],found['scores'],image.width,image.height,nms,
                            config={**CONFIG,'nms_iou':nms_limit,'max_area_ratio':max_area})
        dino_seconds=core+time.perf_counter()-start
        coordinates=[(floor(a),floor(b),ceil(c),ceil(d)) for a,b,c,d in boxes.tolist()]
        needed=list(dict.fromkeys(b for b in coordinates if b not in crop_features))
        for at in range(0,len(needed),8):
            batch=needed[at:at+8]
            start=time.perf_counter()
            vectors=encoder.images([image.crop(b) for b in batch])
            elapsed=(time.perf_counter()-start)/len(batch)
            crop_features.update((b,(x,elapsed)) for b,x in zip(batch,vectors,strict=True))
        X=np.array([crop_features[b][0] for b in coordinates],dtype=np.float32).reshape(-1,512)
        output[key(config)]=dict(boxes=boxes.tolist(),scores=scores.tolist(),X=X.tolist(),
                                  background=(X@background_vectors.T).tolist(), decode_seconds=seconds,
                                  dino_seconds=dino_seconds,clip_seconds=sum(crop_features[b][1] for b in coordinates),
                                  timing_source='measured components; shared CLIP batches')
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('validation','test'))
    mode=parser.parse_args().stage
    if mode=='validation':
        rows=validation_scenes()
        configs=list(geometries())
    else:
        selection=read(OUT/'frozen_validation_plan.json')
        rows=test_scenes()
        configs=[('baseline',.20,.40,.20),('round2_600',.25,.40,.20),tuple(selection['geometry'])]
    base=OUT/f'detection_{mode}'
    base.mkdir(exist_ok=True)
    missing=[r for r in rows if not (base/(r['id']+'.json')).is_file()]
    if not missing:
        return
    process=psutil.Process()
    stop=Event()
    peak=[process.memory_info().rss]
    def sample():
        while not stop.wait(.1):
            peak[0]=max(peak[0],process.memory_info().rss)
    watcher=Thread(target=sample,daemon=True)
    watcher.start()
    start=time.perf_counter()
    try:
        encoder=Encoder(3)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        path=ROOT/'models/dino-clip/dino'
        processor=AutoProcessor.from_pretrained(path,local_files_only=True)
        detector=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True,
            use_safetensors=True).eval().requires_grad_(False).to('cpu')
        tokens=encoder.processor(text=BACKGROUND,padding=True,return_tensors='pt')
        with encoder.torch.inference_mode():
            bg=encoder.torch.nn.functional.normalize(encoder.model.get_text_features(**tokens),dim=-1).numpy()
        setup=time.perf_counter()-start
        for row in missing:
            begin=time.perf_counter()
            runs=estimate(processor,detector,encoder,row,configs,bg)
            path=base/(row['id']+'.json')
            save(path.with_suffix('.part'),dict(**row,runs=runs))
            path.with_suffix('.part').replace(path)
            print(mode,row['id'],round(time.perf_counter()-begin,2),flush=True)
        save(OUT/f'timing_{mode}_{time.time_ns()}.json',dict(cpu_threads=3,batch_limit=8,setup_seconds=setup,
            rss_bytes=max(peak[0],process.memory_info().rss),physical_ram=psutil.virtual_memory().total,
            measured_seconds=time.perf_counter()-start))
    finally:
        stop.set()
        watcher.join()

if __name__=='__main__':
    main()
