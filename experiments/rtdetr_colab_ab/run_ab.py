"""Train or evaluate the isolated BAKEVISION RT-DETR A/B experiment."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
import time

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor


NAMES = ('bagel', 'croissant', 'custardcreambread', 'pizzabread', 'redbeanbread',
         'saltbread', 'soboro', 'whitebread')
MODEL_HASH = 'fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093'
SETTINGS = dict(epochs=15, batch=4, lr=1e-5, weight_decay=1e-4, seed=42, size=640,
                threshold=.25, match_iou=.5, precision='float32')
RUNS = {'A': 'rtdetr_real_only', 'B': 'rtdetr_real_synthetic'}


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


class Bread(Dataset):
    def __init__(self, root, split, arm):
        self.root = root
        data = json.loads((root/f'{split}.coco.json').read_text(encoding='utf-8'))
        self.records = [im for im in data['images'] if split != 'train' or arm != 'A' or im['origin']=='real_single']
        ids = {im['id'] for im in self.records}
        self.annotations = defaultdict(list)
        for annotation in data['annotations']:
            if annotation['image_id'] in ids:
                self.annotations[annotation['image_id']].append(annotation)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root/record['file_name']) as raw:
            image = raw.convert('RGB')
        if image.size != (record['width'], record['height']):
            raise ValueError(f"Image size mismatch: {record['file_name']}")
        return image, dict(image_id=record['id'], annotations=self.annotations[record['id']]), record


def targets(processor, images, annotations):
    encoded = processor(images=list(images), annotations=list(annotations), return_tensors='pt')
    for row in encoded['labels']:
        boxes = row['boxes']
        if not (torch.isfinite(boxes).all() and (boxes>=0).all() and (boxes<=1).all()
                and (boxes[:,2:]>0).all() and (row['class_labels']>=0).all()
                and (row['class_labels']<len(NAMES)).all()):
            raise ValueError('Invalid encoded boxes or class IDs')
    return encoded


def model_and_processor(weights, initializing):
    options = dict(local_files_only=True, use_safetensors=True, disable_custom_kernels=True)
    if initializing:
        labels = dict(enumerate(NAMES))
        with (weights/'model.safetensors').open('rb') as fh:
            if hashlib.file_digest(fh, 'sha256').hexdigest()!=MODEL_HASH:
                raise ValueError('R18 source checkpoint hash mismatch')
        options.update(num_labels=8,id2label=labels,label2id={v:k for k,v in labels.items()},
                       ignore_mismatched_sizes=True)
    model = RTDetrForObjectDetection.from_pretrained(weights, **options)
    if model.config.id2label != dict(enumerate(NAMES)):
        raise ValueError('Unexpected 8-class mapping')
    return model, RTDetrImageProcessor.from_pretrained(weights, local_files_only=True)


def xyxy(box):
    x,y,w,h=box
    return [x,y,x+w,y+h]


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def area(a):
    return max(0,a[2]-a[0])*max(0,a[3]-a[1])


def iou(a,b):
    shared=intersection(a,b)
    return shared/max(area(a)+area(b)-shared,1e-9)


def match(predictions, truth, same_class):
    candidates=sorted(((iou(p['box'],g['box']),i,j) for i,p in enumerate(predictions) for j,g in enumerate(truth)
                       if not same_class or p['class']==g['class']),reverse=True)
    matched={}
    seen=set()
    for overlap,i,j in candidates:
        if overlap<SETTINGS['match_iou']:
            break
        if i not in matched and j not in seen:
            matched[i]=j
            seen.add(j)
    return matched


def truth_for(annotation):
    return [dict(box=xyxy(a['bbox']), **{'class':a['category_id']}) for a in annotation['annotations']]


def detection_metrics(predictions, truth):
    supported=[t for t in truth if t['class'] in range(8)]
    unsupported=[t for t in truth if t['class'] not in range(8)]
    matched=match(predictions,supported,False)
    wrong_or_missing=[p for i,p in enumerate(predictions) if i not in matched]
    ignored=match(wrong_or_missing,unsupported,False)
    scored=[p for i,p in enumerate(predictions) if i in matched]+[p for i,p in enumerate(wrong_or_missing) if i not in ignored]
    correct=sum(predictions[i]['class']==supported[j]['class'] for i,j in matched.items())
    all_locations=match(predictions,truth,False)
    exact=Counter(p['class'] for p in scored)==Counter(t['class'] for t in supported)
    return dict(truth=len(truth),supported=len(supported),unsupported=len(unsupported),
                unsupported_class_counts=dict(Counter(t['class'] for t in unsupported)),
                detected=len(predictions),location_matches_all=len(all_locations),
                location_false_positive_all=len(predictions)-len(all_locations),
                location_missed_all=len(truth)-len(all_locations),location_matches_supported=len(matched),
                ignored_unsupported_detection=len(ignored),
                class_correct=correct, false_positive_supported=len(scored)-correct,
                missed_supported=len(supported)-correct,
                merged_boxes=sum(sum(intersection(p['box'],g['box'])/max(area(g['box']),1e-9)>=.5 for g in truth)>=2
                                 for p in predictions),
                supported_count_exact=exact,full_count_exact=None if unsupported else exact)


def draw_predictions(image, predictions, truth, path):
    canvas=image.copy()
    draw=ImageDraw.Draw(canvas)
    for item in truth:
        draw.rectangle(item['box'],outline='lime',width=3)
        draw.text(item['box'][:2],str(item['class']),fill='lime',stroke_width=1,stroke_fill='black')
    for item in predictions:
        draw.rectangle(item['box'],outline='orange',width=2)
        x,y,_,_=item['box']
        draw.text((x,y+14),f"{NAMES[item['class']]} {item['score']:.2f}",fill='orange',
                  stroke_width=1,stroke_fill='black')
    canvas.save(path)


@torch.inference_mode()
def evaluate(model, processor, data, device, output=None, ap=True, speed=False):
    if ap:
        from torchmetrics.detection import MeanAveragePrecision
        metric=MeanAveragePrecision(class_metrics=True)
    model.eval()
    rows=[]
    timings=[]
    for image, annotation, record in data:
        started=time.perf_counter()
        inputs=processor(images=image,return_tensors='pt').to(device)
        result=model(**inputs)
        result=processor.post_process_object_detection(result,threshold=0.,
            target_sizes=[(image.height,image.width)])[0]
        result={k:v.cpu() for k,v in result.items()}
        boxes=result['boxes']
        boxes[:,0::2].clamp_(0,image.width)
        boxes[:,1::2].clamp_(0,image.height)
        keep=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
        result={k:v[keep] for k,v in result.items()}
        timings.append(time.perf_counter()-started)
        truth=truth_for(annotation)
        selected=[dict(box=b,score=s,**{'class':c}) for b,s,c in
                  zip(result['boxes'].tolist(),result['scores'].tolist(),result['labels'].tolist())
                  if s>=SETTINGS['threshold']]
        if ap:
            metric.update([result],[dict(boxes=torch.tensor([t['box'] for t in truth],dtype=torch.float32).reshape(-1,4),
                                         labels=torch.tensor([t['class'] for t in truth],dtype=torch.int64))])
        if ap:
            tp=len(match(selected,truth,True))
            row=dict(true_positive=tp,false_positive=len(selected)-tp,missed=len(truth)-tp)
        else:
            row=detection_metrics(selected,truth)
        row.update(image=record['file_name'],truth_boxes=truth,predictions=selected)
        rows.append(row)
        if output and (len(rows)<=12 or not ap):
            draw_predictions(image,selected,truth,output/f"prediction_{record['id']}.jpg")
    summary={}
    if ap:
        values=metric.compute()
        tp,fp,fn=(sum(row[k] for row in rows) for k in ('true_positive','false_positive','missed'))
        summary.update(map_50=float(values['map_50']),map_50_95=float(values['map']),
                       ap_by_class={NAMES[int(c)]:float(v) for c,v in zip(values['classes'],values['map_per_class'].flatten())},
                       precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),false_positive=fp,missed=fn)
    if speed:
        warm=timings[1:]
        summary['cpu_seconds']=dict(first=timings[0],warm_mean=statistics.mean(warm),
                                    warm_median=statistics.median(warm),warm_max=max(warm),samples=len(warm))
    return dict(summary=summary,images=rows,threshold=SETTINGS['threshold'],iou=SETTINGS['match_iou'],
                exploratory=not ap)


def seed_all():
    random.seed(SETTINGS['seed'])
    torch.manual_seed(SETTINGS['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SETTINGS['seed'])


def atomic_save(obj, path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(),lr=SETTINGS['lr'],weight_decay=SETTINGS['weight_decay'])


def train_step(model, processor, optimizer, batch, device):
    images,annotations,_=zip(*batch)
    encoded=targets(processor,images,annotations)
    labels=[{k:v.to(device) for k,v in row.items()} for row in encoded.pop('labels')]
    optimizer.zero_grad(set_to_none=True)
    loss=model(**encoded.to(device),labels=labels).loss
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(grad):
        raise FloatingPointError('Non-finite gradients')
    optimizer.step()
    return float(loss.detach()),float(grad)


def smoke(args):
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU required for the one-batch smoke test.')
    from torchmetrics.detection import MeanAveragePrecision

    seed_all()
    device=torch.device('cuda')
    torch.cuda.reset_peak_memory_stats(device)
    data=Bread(args.data,'train','B')
    origins=('synthetic_tray','synthetic_background','real_single')
    wanted=origins[:SETTINGS['batch']]
    indices=[next(i for i,r in enumerate(data.records) if r['origin']==tag) for tag in wanted]
    indices.extend(i for i in range(SETTINGS['batch']) if i not in indices)
    samples=torch.utils.data.Subset(data,indices[:SETTINGS['batch']])
    batch=next(iter(DataLoader(samples,batch_size=SETTINGS['batch'],collate_fn=list,num_workers=0)))
    model,processor=model_and_processor(args.weights,True)
    model.train().to(device)
    optimizer=optimizer_for(model)
    head=model.model.decoder.class_embed[-1].weight
    original=head.detach().clone()
    loss,grad=train_step(model,processor,optimizer,batch,device)
    if torch.equal(head,original) or not optimizer.state:
        raise RuntimeError('Smoke optimizer did not update the classifier')
    torch.cuda.synchronize(device)
    record=dict(batch=len(batch),origins=[r['origin'] for _,_,r in batch],smoke_loss=loss,
                gradient_norm=grad,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                total_vram_mib=round(torch.cuda.get_device_properties(0).total_memory/2**20,1),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated(device)/2**20,1),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved(device)/2**20,1),
                recorded_training_epochs=0)
    # Prove the evaluation backend is installed using a deterministic fixture, not model scores.
    boxes=torch.tensor([[0.,0.,10.,10.]])
    classes=torch.tensor([0])
    metric=MeanAveragePrecision(class_metrics=True)
    metric.update([dict(boxes=boxes,labels=classes,scores=torch.tensor([.9]))],
                  [dict(boxes=boxes,labels=classes)])
    if float(metric.compute()['map_50'])<.99:
        raise RuntimeError('COCO metric fixture failed')
    with tempfile.TemporaryDirectory(prefix='rtdetr_smoke_') as directory:
        folder=Path(directory)
        atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict()),folder/'resume.pt')
        restored=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        if not restored['optimizer']['state'] or not restored['model']:
            raise RuntimeError('Smoke checkpoint did not round-trip')
        write_json(folder/'smoke_log.json',record)
        if json.loads((folder/'smoke_log.json').read_text())!=record:
            raise RuntimeError('Smoke log did not round-trip')
    print(json.dumps(dict(**record,checkpoint_and_log_roundtrip=True),indent=2),flush=True)


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU required for full training. Use the Colab GPU runtime.')
    seed_all()
    device=torch.device('cuda')
    train_data=Bread(args.data,'train',args.arm)
    valid=Bread(args.data,'valid',args.arm)
    out=args.results/RUNS[args.arm]
    out.mkdir(parents=True,exist_ok=True)
    last=out/'resume.pt'
    settings={**SETTINGS,'arm':args.arm,'train_images':len(train_data),'valid_images':len(valid),
              'checkpoint_sha256':MODEL_HASH,'gpu':torch.cuda.get_device_name(0),
              'torch':torch.__version__}
    if (out/'settings.json').exists() and not args.resume:
        raise SystemExit('Run already exists. Use --resume to continue it.')
    if args.resume and not last.is_file():
        raise SystemExit('No completed epoch checkpoint to resume.')
    if args.resume:
        saved_settings=json.loads((out/'settings.json').read_text())
        if {k:v for k,v in saved_settings.items() if k!='gpu'}!={k:v for k,v in settings.items() if k!='gpu'}:
            raise SystemExit('Resume dataset, software version or training settings changed.')
        if saved_settings['gpu']!=settings['gpu']:
            print(f"Resume GPU changed from {saved_settings['gpu']} to {settings['gpu']}",flush=True)
    else:
        write_json(out/'settings.json',settings)
    model, processor=model_and_processor(args.weights,True)
    model.to(device)
    optimizer=optimizer_for(model)
    first, history, best_record=0,[],None
    if args.resume:
        state=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        first,history,best_record=state['next_epoch'],state['history'],state['best_record']
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
        write_json(out/'best.json',best_record)
        write_json(out/'epoch_log.json',history)
    for epoch in range(first,SETTINGS['epochs']):
        generator=torch.Generator().manual_seed(SETTINGS['seed']+epoch)
        loader=DataLoader(train_data,batch_size=SETTINGS['batch'],shuffle=True,generator=generator,
                          collate_fn=list,num_workers=0,drop_last=False)
        model.train()
        losses=[]
        for batch in loader:
            loss,_=train_step(model,processor,optimizer,batch,device)
            losses.append(loss)
        valid_result=evaluate(model,processor,valid,device)
        scores=valid_result['summary']
        history.append(dict(epoch=epoch+1,loss=statistics.mean(losses),optimizer_steps=len(losses),valid=scores))
        if best_record is None or scores['map_50_95']>best_record['map_50_95']:
            # Versioned directories preserve earlier best snapshots on interrupted writes.
            saved=out/f'best_epoch_{epoch+1:02d}'
            model.save_pretrained(saved)
            processor.save_pretrained(saved)
            best_record=dict(epoch=epoch+1,directory=saved.name,map_50_95=scores['map_50_95'])
        atomic_save(dict(next_epoch=epoch+1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                         history=history,best_record=best_record,rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate()),last)
        write_json(out/'best.json',best_record)
        write_json(out/'epoch_log.json',history)
        print(history[-1],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('preflight','smoke','train','evaluate'))
    parser.add_argument('--data',type=Path,default=Path('dataset'))
    parser.add_argument('--weights',type=Path,default=Path('checkpoint_r18'))
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--arm',choices=RUNS,default='A')
    parser.add_argument('--split',choices=('valid','test','dev_trays'),default='valid')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--batch',type=int,choices=(1,2,4),default=SETTINGS['batch'])
    args=parser.parse_args()
    SETTINGS['batch']=args.batch
    if args.action=='train':
        train(args)
    elif args.action=='smoke':
        smoke(args)
    elif args.action=='preflight':
        torch.set_num_threads(min(4,torch.get_num_threads()))
        for arm,n in (('A',1179),('B',1353)):
            assert len(Bread(args.data,'train',arm))==n
            assert len(Bread(args.data,'valid',arm))==257
        assert len(Bread(args.data,'test','A'))==251
        assert len(Bread(args.data,'dev_trays','A'))==2
        seed_all()
        model, processor=model_and_processor(args.weights,True)
        train_set=Bread(args.data,'train','B')
        indices=[next(i for i,r in enumerate(train_set.records) if r['origin']==tag)
                 for tag in ('real_single','synthetic_tray','synthetic_background')]
        images,annotations,_=zip(*(train_set[i] for i in indices))
        encoded=targets(processor,images,annotations)
        assert len(encoded['labels'][2]['boxes'])==0
        model.eval()
        with torch.inference_mode():
            sample={k:v[:1] for k,v in encoded.items() if k!='labels'}
            assert torch.isfinite(model(**sample).logits).all()
        print('A/B counts, 8-class R18, mixed/empty inputs and CPU forward verified.')
    else:
        out=args.results/RUNS[args.arm]
        selected=json.loads((out/'best.json').read_text())
        history=json.loads((out/'epoch_log.json').read_text())
        if [row['epoch'] for row in history]!=list(range(1,SETTINGS['epochs']+1)):
            raise SystemExit('Finish the configured epochs before final evaluation.')
        best=max(history,key=lambda row:row['valid']['map_50_95'])
        if (selected['epoch']!=best['epoch'] or selected['map_50_95']!=best['valid']['map_50_95']
                or selected['directory']!=f"best_epoch_{best['epoch']:02d}"):
            raise SystemExit('Selected checkpoint does not match the completed validation history.')
        device=torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
        if device.type=='cpu':
            torch.set_num_threads(min(4,torch.get_num_threads()))
        model,processor=model_and_processor(out/selected['directory'],False)
        model.to(device)
        folder=out/f'{args.split}_{device.type}'
        folder.mkdir(exist_ok=True)
        result=evaluate(model,processor,Bread(args.data,args.split,args.arm),device,
                        output=folder,ap=args.split!='dev_trays',speed=device.type=='cpu' and args.split!='dev_trays')
        result.update(checkpoint=selected,device=device.type)
        write_json(folder/'evaluation.json',result)
        print(result['summary'])


if __name__=='__main__':
    main()
