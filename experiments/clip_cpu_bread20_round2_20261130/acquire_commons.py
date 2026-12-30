"""Collect attributable Commons candidates. A visual review is required before training."""
import hashlib
import html
import io
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps

OUT = Path(__file__).resolve().parent
BASE = OUT.with_name('clip_cpu_bread20_20261130')
API = 'https://commons.wikimedia.org/w/api.php'
SEARCH = {
  8: ['chocolate muffin', 'chocolate chip muffins'],
  9: ['sausage bread', 'sausage bun', 'sausage pastry', 'sausage ppang'],
  10: ['almond bread bakery', 'almond bun', 'almond bread pastry'],
  11: ['pain au chocolat', 'chocolate croissant pain chocolat'],
  12: ['cinnamon roll', 'cinnamon bun'],
  13: ['melonpan', 'melon pan melon bread'],
  14: ['garlic bread', 'Korean garlic bread', 'garlic baguette'],
  15: ['cheese bread bun', 'cheese bread roll', 'cheese bread bakery'],
  16: ['kkwabaegi', 'Korean twisted doughnut', 'cinnamon sugar twisted doughnut'],
  17: ['egg tart', 'pastel de nata', 'Hong Kong egg tart'],
  18: ['cream filled doughnut', 'cream donut', 'custard filled doughnut', 'Berliner cream'],
  19: ['soft pretzel', 'brezel soft pretzel'],
}
LIMIT = 24
LICENSE = re.compile(r'https?://creativecommons\.org/(?:licenses/by(?:-sa)?/[\w.]+(?:/[\w-]+)?|publicdomain/(?:zero|mark)/1\.0)/?(?:deed\.[\w-]+)?$')


def fetch(url, limit=16_000_000):
    request = Request(url, headers={'User-Agent':'BakevisionResearch/1.0 (offline educational dataset review)'})
    with urlopen(request, timeout=12) as reply:
        data = reply.read(limit+1)
    if len(data)>limit:
        raise ValueError('file exceeds download limit')
    return data


def get_candidates(task):
    class_id, search = task
    params = dict(action='query', generator='search', gsrsearch=search, gsrnamespace=6, gsrlimit=18,
                  prop='imageinfo', iiprop='url|extmetadata|mime|size|sha1|timestamp', format='json')
    try:
        response = json.loads(fetch(API+'?'+urlencode(params)))
    except (OSError, ValueError) as exc:
        print('search error', class_id, search, str(exc), flush=True)
        return []
    return extract_candidates(response,class_id)


def extract_candidates(response,class_id):
    candidates=[]
    for page in sorted(response.get('query',{}).get('pages',{}).values(),key=lambda p:p.get('index',0)):
        if 'imageinfo' not in page:
            continue
        info = page['imageinfo'][0]
        md = info['extmetadata']
        def clean(key):
            return html.unescape(re.sub('<[^>]+>', '', md.get(key,{}).get('value',''))).strip()
        url, author = clean('LicenseUrl'), clean('Artist')
        if (info['mime'] not in {'image/jpeg','image/png','image/webp'} or
                not 220 <= min(info['width'],info['height']) or info['size']>16_000_000 or
                not LICENSE.fullmatch(url) or not author or 'unknown' in author.casefold() or clean('Restrictions')):
            continue
        candidates.append(dict(id=str(page['pageid']), class_id=class_id, title=page['title'],
                               author=author, source_url=info['descriptionurl'], image_url=info['url'],
                               license=clean('LicenseShortName'), license_url=url,
                               credit=clean('Credit'), description=clean('ImageDescription'), version=info['timestamp'],
                               thumbnail_url=info.get('thumburl'),commons_sha1=info.get('sha1')))
    return candidates


def acquire(row):
    dest=OUT/'originals'/f"{row['id']}.jpg"
    url = row.get('thumbnail_url') or row['image_url']
    suffix = 'thumbnail' if row.get('thumbnail_url') else 'original'
    raw=OUT/'originals'/f"{row['id']}.{suffix}"
    if suffix == 'thumbnail':
        dest=dest.with_name(f"{row['id']}-thumbnail.jpg")
    try:
        if not raw.is_file():
            data=fetch(url)
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            raw.write_bytes(data)
        data=raw.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail((1000,1000))
            im.save(dest,quality=93)
        return {**row,'path':dest.relative_to(OUT).as_posix(),
                'original_path':raw.relative_to(OUT).as_posix(),
                'downloaded_url':url,'download_kind':suffix,
                'original_sha256':hashlib.sha256(data).hexdigest()}
    except (OSError,ValueError) as exc:
        return {**row,'error':str(exc)}


def main():
    (OUT/'originals').mkdir(exist_ok=True)
    previous = json.loads((BASE/'extras.json').read_text(encoding='utf-8'))
    old_titles = {r['source_url'].split('File:')[-1] for r in previous if 'commons.wikimedia.org' in r['source_url']}
    from urllib.parse import unquote
    groups=defaultdict(dict)
    with ThreadPoolExecutor(4) as pool:
        for results in pool.map(get_candidates,[(i,f) for i,queries in SEARCH.items() for f in queries]):
            for row in results:
                if unquote(row['title'][5:]).replace(' ','_') in {unquote(t) for t in old_titles}:
                    continue
                groups[row['class_id']][row['id']]=row
        tasks=[row for group in groups.values() for row in list(group.values())[:LIMIT]]
        # A Commons file can be returned by multiple product queries. Fetch it once.
        fetched={row['id']:row for row in pool.map(acquire,{r['id']:r for r in tasks}.values())}
    records=[{**fetched[r['id']], 'class_id':r['class_id']} for r in tasks]
    (OUT/'candidates.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for cid in SEARCH:
        photos=[r for r in records if r['class_id']==cid and 'path' in r]
        manifest=[f"{row['id']} {row['title']} [{row['author']}]" for row in photos]
        print(cid,len(photos),'/ downloaded',len(groups[cid]),'eligible',flush=True)
        if not photos:
            continue
        sheet=Image.new('RGB',(900,160*((len(photos)+5)//6)),'white')
        draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(photos):
            x,y=(i%6)*150,(i//6)*160
            with Image.open(OUT/row['path']) as img:
                img.thumbnail((146,134))
                sheet.paste(img,(x+(150-img.width)//2,y))
            draw.text((x+4,y+136),f"{i:02d}  {row['id']}",fill='black')
        sheet.save(OUT/f'contact_{cid}.jpg',quality=85)
        (OUT/f'contact_{cid}.txt').write_text('\n'.join(manifest)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
