"""Fetch a small, targeted set of standard thumbnails offered by Wikimedia Commons."""
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.error import HTTPError

from acquire_commons import API, OUT, acquire, extract_candidates, fetch

FILES = {
    9: ['SausageBun.jpg', 'Danish-style sausage buns.jpg', 'Walmart Marketside Danish sausage buns (1).jpg'],
    10: ['Pãozinho fino.jpg', 'Lemon posset with almond bread (295848437).jpg'],
    12: ['Cinnamon bun.jpg', 'Cinnamon bun - Bread & Milk 2024-11-18.jpg',
         '2021-12-25 10 58 36 A cinnamon roll in the Dulles section of Sterling, Loudoun County, Virginia.jpg'],
    14: ['Korean cream cheese garlic bread.jpg', 'Garlic bread.jpg', 'Garlic stuffed bread.jpg'],
    15: ['Cheese bread.jpg', 'Cheesebread.jpg'],
    16: ['Kkwabaegi.jpg', 'Pastry-dough kkwabaegi.jpg'],
    18: ['Krispy Kreme Cream Filled Doughnuts (44634627932).jpg',
         'Puntarenas, Costa Rica - Puntarenas\' Cream Filled Doughnuts.png',
         'Glazed Bavarian Creme Doughnut - Donut Factory - 27 November 2022.jpg',
         'BostonCreme - heavyfilling.jpg'],
}


def main():
    titles = {'File:'+file:cid for cid,files in FILES.items() for file in files}
    params=dict(action='query',titles='|'.join(titles),prop='imageinfo',
                iiprop='url|extmetadata|mime|size|sha1|timestamp',iiurlwidth=500,format='json')
    try:
        response = json.loads(fetch(API+'?'+urlencode(params)))
    except HTTPError as exc:
        (OUT/'targeted.json').write_text('[]\n',encoding='utf-8')
        print('Targeted API unavailable:',exc,flush=True)
        return
    (OUT/'originals').mkdir(exist_ok=True)
    rows=[]
    for page in response.get('query',{}).get('pages',{}).values():
        if page['title'] in titles:
            rows.extend(extract_candidates({'query':{'pages':{'target':page}}},titles[page['title']]))
    with ThreadPoolExecutor(2) as workers:
        results=list(workers.map(acquire,rows))
    (OUT/'targeted.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print([(r['class_id'],r['id'],r.get('path',r.get('error'))) for r in results],flush=True)


if __name__=='__main__':
    main()
