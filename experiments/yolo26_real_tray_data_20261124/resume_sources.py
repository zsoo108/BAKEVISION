import requests,re,json,html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from PIL import Image, ImageOps, ImageDraw
OUT=Path("experiments/yolo26_real_tray_data_20261124/screening")
API="https://commons.wikimedia.org/w/api.php"
def api(**q):
 r=requests.get(API,params=dict(format="json",**q),timeout=13)
 r.raise_for_status()
 return r.json()
categories=["Croissants","Croissants in France","Croissants in Germany","Croissants in Japan","Croissants in the United States","Bagels"]
def get_cat(cat):
 try:
  return api(action="query",list="categorymembers",cmtitle="Category:"+cat,cmtype="file",cmlimit=300)["query"]["categorymembers"]
 except Exception as e:
  print(cat,str(e)[:110],flush=True);return []
with ThreadPoolExecutor(max_workers=5) as pool:
 rows={x["pageid"]:x for group in pool.map(get_cat,categories) for x in group if re.search(r'\.(jpe?g|png|webp)$',x["title"],re.I)}
rows=sorted(rows.values(),key=lambda x:(not bool(re.search(r'croissants|bagels|tray|basket|batch|baked',x["title"],re.I)), x["title"]))
print("titles",len(rows),flush=True)
(OUT/"title_list.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
def get_meta(batch):
 try:
  q=api(action="query",pageids="|".join(str(r["pageid"]) for r in batch),prop="imageinfo",iiprop="url|extmetadata",iiextmetadatafilter="LicenseShortName|LicenseUrl|Artist|ImageDescription|DateTimeOriginal",iiurlwidth=330)
  return q["query"]["pages"]
 except Exception as e:print("metadata",str(e)[:100],flush=True);return {}
part=rows[:220]
with ThreadPoolExecutor(max_workers=4) as pool:
 meta={k:v for batch in pool.map(get_meta,[part[i:i+12] for i in range(0,len(part),12)]) for k,v in batch.items()}
results=[]
for r in part:
 page=meta.get(str(r["pageid"]),{})
 if not page.get("imageinfo"):continue
 m=page["imageinfo"][0]; f={k:html.unescape(re.sub("<[^>]+>"," ",v["value"])).strip() for k,v in m.get("extmetadata",{}).items()}
 if not re.fullmatch(r"CC (?:BY(?:-SA)? [1-4]\.0|0)|Public domain",f.get("LicenseShortName",""),re.I):continue
 if not f.get("Artist") and f["LicenseShortName"]!="Public domain":continue
 results.append(dict(r,original=m["url"],thumb=m.get("thumburl",m["url"]),page=m["descriptionurl"],**f))
for i,r in enumerate(results,1):r["id"]=i
(OUT/"sources.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
print("licensed",len(results),flush=True)
def download(r):
 try:
  h=requests.get(r["thumb"],timeout=9)
  if not h.ok:
   h=requests.get(r["original"],timeout=10,stream=True)
  if not h.ok:return r["id"],h.status_code
  if int(h.headers.get("Content-Length",0))>15000000:h.close();return r["id"],"too_large"
  b=h.content;h.close()
  im=ImageOps.exif_transpose(Image.open(BytesIO(b))).convert("RGB")
  im.thumbnail((330,330))
  im.save(OUT/f'{r["id"]:03}.jpg',quality=90)
  return r["id"],200
 except Exception as e:return r["id"],str(e)[:150]
with ThreadPoolExecutor(max_workers=7) as pool:
 downloaded=list(pool.map(download,results))
(OUT/"download_status.json").write_text(json.dumps(downloaded,indent=2))
ok=[i for i,s in downloaded if s==200]
print("downloaded",len(ok),flush=True)
for j in range(0,len(ok),30):
 sheet=Image.new("RGB",(900,650),"#eeeeee");d=ImageDraw.Draw(sheet)
 for k,i in enumerate(ok[j:j+30]):
  im=Image.open(OUT/f"{i:03}.jpg");im.thumbnail((146,110))
  x,y=k%6*150,k//6*130
  sheet.paste(im,(x,y));d.text((x+2,y+112),str(i),fill="black")
 sheet.save(OUT/f"screen_{j//30+1:02}.jpg")

