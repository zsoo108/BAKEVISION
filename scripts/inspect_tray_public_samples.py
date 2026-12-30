"""Download only explicitly public example thumbnails, then one official API check/project.
No archive export, guessed asset paths, credentials, inference, or training.
"""
from pathlib import Path
import hashlib
import io
import json
import os
import urllib.error
import urllib.request
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/tray_dataset_review/20261116_roboflow'
UA='AI-Bakery-POS-Review/0.3 (eight public dataset examples; no inference)'
SOURCES={
    'bakeryv2':{'workspace':'funkey','owner':'Funkey','project_images':160,'version_images':160,
        'user':'9bgU612lP0bSSxexRuWWnupBjQU2','ids':['01Tq3I7FCT4bvz2N09iu','06HNz17HqNlmXUnN2vES','0HJ8jMRITZIPRve4LHl1','0MttCZMVi728kZISa9KD']},
    'bakery-bread-checkout':{'workspace':'-l9phg','owner':'s Workspace','project_images':60,'version_images':144,
        'user':'7IvNhVlmhaec1XSPfeNRQChkcix1','ids':['12DTSqFqHT79vFt98A93','1Q7RYGgC5hqtNAK7vm5E','2ib57NimRiuwRYkopk9h','4jxruFUx2HrBZ20fLJUv']},
}


def get(url,limit):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':UA}),timeout=20) as r:
        data=r.read(limit+1)
        if len(data)>limit:raise ValueError('bounded response size exceeded')
        return data


def main():
    if (OUT/'public_sample_manifest.json').exists():raise FileExistsError('Use the preserved manifest; do not redownload.')
    rows=[];issues=[]
    for project,source in SOURCES.items():
        for sid in source['ids']:
            # These exact URLs are public examples linked on the licensed project page.
            url=f'https://source.roboflow.com/{source["user"]}/{sid}/thumb.jpg'
            try:
                data=get(url,2_000_000)
                with Image.open(io.BytesIO(data)) as im:im.load();size=im.size
                path=OUT/'images'/f'{project}__{sid}.jpg';path.write_bytes(data)
                rows.append({'sample_id':project+'__'+sid,'dataset':project,'image_path':path.relative_to(ROOT).as_posix(),
                    'source_url':url,'project_url':f'https://universe.roboflow.com/{source["workspace"]}/{project}',
                    'author_credit':source['owner'],'license':'CC BY 4.0 (project page declaration)',
                    'license_url':'https://creativecommons.org/licenses/by/4.0/','source_kind':'explicitly public example thumbnail',
                    'dataset_version':1,'version_membership_verified':False,'width':size[0],'height':size[1],
                    'sha256':hashlib.sha256(data).hexdigest(),'original_full_resolution_acquired':False,
                    'source_label_acquired':False,'training_approved':False})
            except Exception as e:
                issues.append({'project':project,'phase':'public example','status':getattr(e,'code',None),'error':type(e).__name__})
                # No retries, path variations, or further requests to this asset origin on auth/rate error.
                if getattr(e,'code',None) in [401,403,429]:break
    (OUT/'public_sample_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    api_checks=[]
    # Keys are checked for presence only. Do not send an unknown key or expose it in a URL/log.
    key_present=any(bool(os.getenv(k)) for k in ['ROBOFLOW_API_KEY','ROBOFLOW_KEY'])
    for project,source in SOURCES.items():
        url=f'https://api.roboflow.com/{source["workspace"]}/{project}/1'
        try:
            get(url,100_000);status=200
        except urllib.error.HTTPError as e:status=e.code
        except Exception as e:status=type(e).__name__
        api_checks.append({'dataset':project,'url':url,'status':status,'key_present':key_present,
            'download_export_attempted':False,'archive_bytes_downloaded':0,
            'policy':'One metadata request only; stop on auth/rate error; no alternative export/asset endpoint attempts afterward.'})
    (OUT/'metadata/access_checks.json').write_text(json.dumps(api_checks,indent=2),encoding='utf-8')
    (OUT/'metadata/acquisition_issues.json').write_text(json.dumps(issues,indent=2),encoding='utf-8')
    for project in SOURCES:
        group=[r for r in rows if r['dataset']==project]
        sheet=Image.new('RGB',(1200,430),'white');d=ImageDraw.Draw(sheet)
        for n,row in enumerate(group):
            im=Image.open(ROOT/row['image_path']).convert('RGB');im.thumbnail((290,345))
            sheet.paste(im,(n*300,45));d.text((n*300+3,5),row['sample_id'].split('__')[1],fill='black')
            d.text((n*300+3,24),'PUBLIC PREVIEW / NO LABEL FILE',fill='#b45f00')
        sheet.save(OUT/'visualizations'/f'{project}_public_previews.jpg',quality=95)
    print(json.dumps({'public_preview_images':len(rows),'paired_original_labels':0,'api_checks':api_checks},indent=2))


if __name__=='__main__':main()
