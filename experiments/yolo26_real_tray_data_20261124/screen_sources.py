import json,re,html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import requests
from PIL import Image,ImageDraw,ImageOps
out=Path(__file__).resolve().parent
cache=out/'screening';cache.mkdir(exist_ok=True)
url='https://commons.wikimedia.org/w/api.php'
headers={'User-Agent':'BAKEVISION annotation research (contact: https://commons.wikimedia.org/)'}
categories=['Croissants','Croissants in France','Croissants in Germany','Croissants in Japan','Croissants in the United States','Bagels']
def category(name):
 q=dict(action='query',generator='categorymembers',gcmtitle='Category:'+name,gcmtype='file',gcmlimit='100',
        prop='imageinfo',iiprop='url|extmetadata',iiextmetadatafilter='LicenseShortName|LicenseUrl|Artist|ImageDescription|DateTimeOriginal',
        iiurlwidth=320,format='json')
 records=[]
 for _ in range(3):
  d=requests.get(url,params=q,headers=headers,timeout=25).json()
  for page in d.get('query',{}).get('pages',{}).values():
   if not page.get('imageinfo'):continue
   m=page['imageinfo'][0]
   fields={k:html.unescape(re.sub('<[^>]+>',' ',v['value'])).strip() for k,v in m.get('extmetadata',{}).items()}
   if not re.search(r'\.(jpeg|jpg|png|webp)$',page['title'],re.I):continue
   if not re.fullmatch(r'CC (?:BY(?:-SA)? [1-4]\.0|0)|Public domain',fields.get('LicenseShortName',''),re.I):continue
   if not fields.get('Artist') and fields['LicenseShortName']!='Public domain':continue
   records.append(dict(title=page['title'],pageid=page['pageid'],page=m['descriptionurl'],thumb=m.get('thumburl',m['url']),
      original=m['url'],category=name,**fields))
  if not d.get('continue'):break
  q.update(d['continue'])
 return records
rows={}
with ThreadPoolExecutor(max_workers=4) as pool:
 for name, rr in zip(categories,pool.map(category,categories)):
  print(name,len(rr),flush=True)
  for r in rr:rows.setdefault(r['pageid'],r)
rr=list(rows.values())
rr.sort(key=lambda r:(r['category']!='Croissants',r['category']=='Bagels',not bool(re.search(r'croissants|tray|freshly|baked|plate|basket|bagels|croissant',r['title'],re.I))))
for i,r in enumerate(rr,1):r['id']=i
(cache/'sources.json').write_text(json.dumps(rr,ensure_ascii=False,indent=2),encoding='utf8')
def thumb(r):
 p=cache/f'{r["id"]:03}.jpg'
 try:
  with requests.get(r['thumb'],headers=headers,timeout=16) as resp:
   if resp.ok:
    im=ImageOps.exif_transpose(Image.open(BytesIO(resp.content))).convert('RGB')
    im.thumbnail((320,320))
    im.save(p,quality=89)
    return True
   return (r['id'],resp.status_code)
 except (requests.RequestException,OSError) as ex:return(r['id'],str(ex)[:120])
with ThreadPoolExecutor(max_workers=7) as pool:
 results=list(pool.map(thumb,rr))
print('downloaded previews',results.count(True),'of',len(rr),flush=True)
(cache/'download_status.json').write_text(json.dumps(results,indent=2))
approved=[r for r,result in zip(rr,results) if result is True]
for page,start in enumerate(range(0,len(approved),30),1):
 canvas=Image.new('RGB',(900,650),'#efefef');d=ImageDraw.Draw(canvas)
 for i,r in enumerate(approved[start:start+30]):
  x,y=i%6*150,i//6*130
  im=Image.open(cache/f'{r["id"]:03}.jpg');im.thumbnail((146,107))
  canvas.paste(im,(x,y));d.text((x+3,y+108),str(r['id'])+' '+r['category'][:14],fill='black')
 canvas.save(cache/f'screen_{page:02}.jpg')

