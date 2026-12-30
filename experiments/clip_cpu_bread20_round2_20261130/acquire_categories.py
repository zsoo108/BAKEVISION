"""Sample standard Wikimedia thumbnail sizes from five bakery categories."""
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, unquote
from urllib.error import HTTPError

from acquire_commons import API, BASE, OUT, acquire, extract_candidates, fetch

CATEGORIES = {8:'Chocolate muffins',11:'Pains au chocolat',13:'Melonpan',
              17:'Egg tarts',19:'Pretzels',16:'Kkwabaegi'}


def gather(cid, category):
    args = dict(action='query', generator='categorymembers', gcmtitle='Category:'+category,
                gcmtype='file', gcmlimit=20, prop='imageinfo',
                iiprop='url|extmetadata|mime|size|sha1|timestamp', iiurlwidth=500, format='json')
    try:
        return extract_candidates(json.loads(fetch(API+'?'+urlencode(args))),cid)
    except HTTPError as exc:
        print(cid,exc,flush=True)
        return []


def main():
    previous = json.loads((BASE/'extras.json').read_text(encoding='utf-8'))
    def title(url):
        return unquote(url.split('File:')[-1]).replace(' ','_').casefold()
    old = {title(r['source_url']) for r in previous}
    rows=[]
    for cid,category in CATEGORIES.items():
        rows.extend(row for row in gather(cid,category) if title(row['title']) not in old)
    with ThreadPoolExecutor(2) as pool:
        results=[]
        for row in pool.map(acquire,rows):
            results.append(row)
            if 'path' in row:
                print(row['class_id'],row['id'],row['title'],flush=True)
    (OUT/'category_candidates.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
