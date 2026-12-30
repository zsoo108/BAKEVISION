"""Stage previously reviewed local candidates that were unused in round one."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = OUT.with_name('clip_cpu_bread20_20261130')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    previous = {r['sha256'] for r in read(BASE/'dataset.json')}
    special = read(ROOT/'data/bread20_recheck_v1/reviews.json')['reviews']
    originals = read(ROOT/'data/bread20_review_workspace/reviews.json')['reviews']
    rows = []
    for sid, review in {**originals,**special}.items():
        source = review['source_record']
        if (review['status']!='fit' or not all(review['checks'].values()) or not review['boxes'] or
                source.get('sha256') in previous or not all(source.get(k) for k in
                    ('author','source_url','license','license_url'))):
            continue
        box = max(review['boxes'],key=lambda b:b['w']*b['h'])
        cls = box['class_id']
        if cls < 8 or any(b['class_id']!=cls for b in review['boxes']):
            continue
        img = ROOT/source['image_path']
        if not img.is_file():
            continue
        rows.append(dict(id=sid,class_id=cls,path=source['image_path'],local=True,
            original_sha256=source['sha256'],source_url=source['source_url'],image_url=source['source_url'],
            license=source['license'],license_url=source['license_url'],author=source['author'],
            version=review['reviewed_at'],bbox=[box[k] for k in ('x','y','w','h')]))
    (OUT/'local_candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if not rows:
        return
    sheet=Image.new('RGB',(900,160*((len(rows)+5)//6)),'white')
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(rows):
        x,y=(i%6)*150,(i//6)*160
        with Image.open(ROOT/row['path']) as img:
            img=ImageOps.exif_transpose(img).convert('RGB')
            nx,ny,nw,nh=row['bbox']
            img=img.crop(((nx-nw/2)*img.width,(ny-nh/2)*img.height,(nx+nw/2)*img.width,(ny+nh/2)*img.height))
            img.thumbnail((146,136))
            sheet.paste(img,(x+(150-img.width)//2,y))
        draw.text((x+4,y+136),f"{i:02d} class={row['class_id']}",fill='black')
        print(i,row['id'],row['class_id'], row['author'])
    sheet.save(OUT/'local_contact.jpg',quality=89)


if __name__=='__main__':
    main()
