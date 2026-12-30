"""Bounded public sample collection, no model use and no training.

Writes only to a new review folder. Does not edit original datasets or inventory.
Commons assets require explicit per-file free-license metadata; Open Images uses
official bbox and attribution metadata. Existing bbox labels are never invented.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = 'AI-Bakery-POS-SampleReview/0.1 (bounded educational image quality review)'
CLASSES = {8:'chocolate_muffin',11:'pain_au_chocolat',13:'melon_bread',17:'egg_tart',19:'pretzel'}
CATEGORIES = {8:'Chocolate muffins',11:'Pains au chocolat',13:'Melonpan',17:'Egg tarts'}
API = 'https://commons.wikimedia.org/w/api.php'
MIB = 1024*1024


def fetch(url, limit=8*MIB):
    req=urllib.request.Request(url,headers={'User-Agent':UA})
    with urllib.request.urlopen(req,timeout=25) as response:
        if int(response.headers.get('Content-Length','0') or 0)>limit:
            raise ValueError('response exceeds configured byte limit')
        data=response.read(limit+1)
        if len(data)>limit:raise ValueError('response exceeds configured byte limit')
        return data


def api(**params):
    return json.loads(fetch(API+'?'+urllib.parse.urlencode(dict(action='query',format='json',maxlag=5,**params)),2*MIB))


def clean(value):
    return html.unescape(re.sub('<[^>]+>','',value or '')).strip()


class Collector:
    def __init__(self,out,limit,resume=False):
        self.out=out;self.limit=limit;self.records=[];self.failures=[];self.bytes=0
        self.commons_rate_limited=False
        for sub in ['images','labels','metadata','visualizations']:(out/sub).mkdir(parents=True,exist_ok=True)
        if resume:
            self.records=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
            self.failures=json.loads((out/'acquisition_issues.json').read_text(encoding='utf-8'))
            self.bytes=sum((ROOT/r['image_path']).stat().st_size for r in self.records)

    def save(self):
        (self.out/'manifest.json').write_text(json.dumps(self.records,ensure_ascii=False,indent=2),encoding='utf-8')
        (self.out/'acquisition_issues.json').write_text(json.dumps(self.failures,ensure_ascii=False,indent=2),encoding='utf-8')

    def commons(self,cid):
        already={r['sample_id'] for r in self.records if r['target_class_id']==cid}
        if len(already)>=self.limit:return
        category=CATEGORIES[cid]
        data=api(list='categorymembers',cmtitle='Category:'+category,cmtype='file',cmlimit=80)
        (self.out/'metadata'/f'commons_category_{cid}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        members=data.get('query',{}).get('categorymembers',[])
        # Category membership alone can include stores, packaging, diagrams etc.
        # Acquire plausible photos only; manual review still decides acceptance.
        patterns={8:r'muffin',11:r'chocolat|chocolatine',13:r'melon|メロン',17:r'tart|pastel|nata|蛋撻|蛋挞'}
        candidates=[m for m in members if re.search(patterns[cid],m['title'],re.I)
                    and not re.search(r'\.svg$|\.pdf$|\.webm$|\.ogg$|logo|map|menu|recipe|shopfront|signboard',m['title'],re.I)]
        acquired=len(already)
        for start in range(0,len(candidates),5):
            if acquired>=self.limit:break
            group=candidates[start:start+5]
            response=api(pageids='|'.join(str(m['pageid']) for m in group),prop='imageinfo',
                         iiprop='url|size|mime|sha1|timestamp|extmetadata',iiurlwidth=1280,
                         iiextmetadatafilter='LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|UsageTerms|Copyrighted|AttributionRequired|Restrictions|DateTimeOriginal')
            for page in sorted(response.get('query',{}).get('pages',{}).values(),key=lambda p:p.get('title','')):
                if acquired>=self.limit:break
                try:
                    iid=f'commons_c{cid}_{page["pageid"]}'
                    if iid in already:continue
                    info=page['imageinfo'][0];meta=info.get('extmetadata',{})
                    val=lambda key:clean(meta.get(key,{}).get('value',''))
                    license_name=val('LicenseShortName');license_url=val('LicenseUrl')
                    if not (re.fullmatch(r'CC BY(?:-SA)? [1-4]\.0',license_name) or license_name in ['CC0','CC0 1.0','Public domain']):
                        raise ValueError('free license not explicitly allowed: '+license_name)
                    if val('Restrictions'):raise ValueError('additional restrictions require review')
                    if info.get('mime') not in ['image/jpeg','image/png']:raise ValueError('not JPEG/PNG photo')
                    if min(info.get('width',0),info.get('height',0))<256:raise ValueError('source below 256 pixels')
                    if self.bytes>=120*MIB:raise ValueError('global image byte cap reached')
                    if not info.get('thumburl'):raise ValueError('standard thumbnail URL unavailable; no original retry')
                    extension='.jpg' if info['mime']=='image/jpeg' else '.png'
                    path=self.out/'images'/(iid+extension)
                    content=fetch(info['thumburl'])
                    if self.bytes+len(content)>120*MIB:raise ValueError('global image byte cap reached')
                    path.write_bytes(content);self.bytes+=len(content)
                    metadata_path=self.out/'metadata'/(iid+'.json')
                    metadata_path.write_text(json.dumps(page,ensure_ascii=False,indent=2),encoding='utf-8')
                    self.records.append(dict(sample_id=iid,target_class_id=cid,target_class=CLASSES[cid],
                        source='Wikimedia Commons',source_dataset='Category:'+category,
                        source_version=info.get('timestamp'),source_file=page['title'],source_url=info['descriptionurl'],
                        image_url=info['thumburl'],original_image_url=info['url'],download_variant='provider_1280px_thumbnail',original_dimensions=[info['width'],info['height']],license=license_name,license_url=license_url,author=val('Artist'),credit=val('Credit'),
                        description=val('ImageDescription'),image_path=str(path.relative_to(ROOT)),
                        metadata_path=str(metadata_path.relative_to(ROOT)),sha256=hashlib.sha256(content).hexdigest(),
                        bbox_label_path=None,bbox_count=0,label_state='unlabelled',review_status='pending',
                        collected_at='2026-11-16',source_category_only=True))
                    acquired+=1;self.save();print('downloaded',iid,flush=True);time.sleep(1)
                except Exception as exc:
                    self.failures.append(dict(source='Wikimedia Commons',target_class_id=cid,file=page.get('title'),reason=str(exc)[:220]))
                    if isinstance(exc,urllib.error.HTTPError) and exc.code==429:
                        self.commons_rate_limited=True;self.save();return
            self.save()

    def openimages(self):
        # Official validation metadata only; no full image archive or training annotations.
        sources={
          'classes':'https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv',
          'boxes':'https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv',
          'images':'https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv'}
        payload={}
        for name,url in sources.items():
            data=fetch(url,24*MIB);payload[name]=data
            (self.out/'metadata'/('oid_'+name+'.csv')).write_bytes(data)
            print('metadata',name,len(data),flush=True)
        class_rows=list(csv.reader(io.StringIO(payload['classes'].decode('utf-8-sig'))))
        mid=next(row[0] for row in class_rows if row[1]=='Pretzel')
        boxes=defaultdict(list)
        for row in csv.DictReader(io.StringIO(payload['boxes'].decode('utf-8-sig'))):
            if row['LabelName']==mid:boxes[row['ImageID']].append(row)
        image_meta={r['ImageID']:r for r in csv.DictReader(io.StringIO(payload['images'].decode('utf-8-sig'))) if r['ImageID'] in boxes}
        candidates=[]
        for iid,rows in sorted(boxes.items()):
            if any(r.get('IsGroupOf')!='0' or r.get('IsDepiction')!='0' for r in rows):continue
            meta=image_meta.get(iid,{})
            if not meta.get('License','').startswith('https://creativecommons.org/licenses/by/2.0') and not meta.get('License','').startswith('http://creativecommons.org/licenses/by/2.0'):continue
            candidates.append((iid,rows,meta))
        print('Open Images eligible pretzel metadata',len(candidates),flush=True)
        acquired=sum(r['target_class_id']==19 for r in self.records)
        for iid,rows,meta in candidates:
            if acquired>=self.limit:break
            sample=f'oidv7_val_c19_{iid}'
            url=f'https://open-images-dataset.s3.amazonaws.com/validation/{iid}.jpg'
            try:
                if self.bytes>=120*MIB:raise ValueError('global image byte cap reached')
                content=fetch(url)
                if self.bytes+len(content)>120*MIB:raise ValueError('global image byte cap reached')
                image_path=self.out/'images'/(sample+'.jpg');image_path.write_bytes(content);self.bytes+=len(content)
                label_path=self.out/'labels'/(sample+'.txt');lines=[]
                for r in rows:
                    xmin,xmax,ymin,ymax=[float(r[k]) for k in ['XMin','XMax','YMin','YMax']]
                    lines.append(f'19 {(xmin+xmax)/2:.8f} {(ymin+ymax)/2:.8f} {xmax-xmin:.8f} {ymax-ymin:.8f}')
                label_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
                metadata_path=self.out/'metadata'/(sample+'.json')
                metadata_path.write_text(json.dumps(dict(image=meta,original_boxes=rows,source_urls=sources),ensure_ascii=False,indent=2),encoding='utf-8')
                self.records.append(dict(sample_id=sample,target_class_id=19,target_class='pretzel',source='Open Images',
                    source_dataset='Open Images V7 validation; official V5 bbox release linked by V7',
                    source_version='2018_04 image metadata / V5 validation bbox / V7 class list',source_file=iid,
                    source_url=meta.get('OriginalLandingURL') or meta.get('OriginalURL'),image_url=url,
                    license='CC BY 2.0 (image metadata)',license_url=meta['License'],annotation_license='CC BY 4.0',
                    author=meta.get('Author',''),credit=meta.get('Title',''),description=meta.get('Title',''),
                    image_path=str(image_path.relative_to(ROOT)),metadata_path=str(metadata_path.relative_to(ROOT)),
                    sha256=hashlib.sha256(content).hexdigest(),bbox_label_path=str(label_path.relative_to(ROOT)),
                    bbox_count=len(lines),label_state='source_bbox_converted_not_reviewed',review_status='pending',collected_at='2026-11-16'))
                acquired+=1;self.save();print('downloaded',sample,flush=True)
            except Exception as exc:self.failures.append(dict(source='Open Images',file=iid,reason=str(exc)[:220]));self.save()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--per-class',type=int,default=15);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not 1<=args.per_class<=20:raise ValueError('sample limit must be 1..20 per class')
    out=Path(args.output).resolve()
    if out.exists() and not args.resume:raise FileExistsError('Use a new output path or explicitly resume; existing review data must not be overwritten.')
    if not out.is_relative_to(ROOT/'data'/'bread20_samples'):raise ValueError('Output must be below data/bread20_samples')
    collector=Collector(out,args.per_class,resume=args.resume)
    for cid in CATEGORIES:
        if collector.commons_rate_limited:
            collector.failures.append(dict(source='Wikimedia Commons',target_class_id=cid,reason='not attempted after server rate limit'));collector.save();continue
        try:collector.commons(cid)
        except Exception as exc:
            collector.failures.append(dict(source='Wikimedia Commons',target_class_id=cid,reason=str(exc)[:220]));collector.save()
    try:collector.openimages()
    except Exception as exc:collector.failures.append(dict(source='Open Images',target_class_id=19,reason=str(exc)[:220]));collector.save()
    print('TOTAL_FILES',len(collector.records),'IMAGE_BYTES',collector.bytes,flush=True)


if __name__=='__main__':main()
