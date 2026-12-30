"""Build train-only bakery tray composites from reviewed, split-safe masks."""
import csv
import hashlib
import json
import random
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path("artifacts/rtdetr_bread_dataset_v1")
OUT = Path("experiments/synthetic_tray_train_200")
W, H = 720, 540
SIZE = W, H
SEED = 263071
SIZES = [n for n, count in [(3,33),(4,33),(5,34),(6,34),(7,33),(8,33)] for _ in range(count)]
REFERENCE = [1, 1.24, .91, 1.43, .89, 1.05, .94]
KERNEL = np.ones((5,5), np.uint8)
REJECTED_MASKS = {"5-3": "Pale halo and source background at upper rim."}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def phash(image):
    arr = np.array(image.convert("L").resize((32,32), Image.Resampling.LANCZOS), dtype=np.float32)
    small = cv.dct(arr)[:8,:8].ravel()
    bits = small > np.median(small)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def mask_bbox(mask):
    yy, xx = np.nonzero(mask)
    return [int(xx.min()), int(yy.min()), int(xx.max()-xx.min()+1), int(yy.max()-yy.min()+1)]


def prepare(asset, cls, rng):
    angle = rng.uniform(-65,65)
    longest = rng.uniform(84,126)*REFERENCE[cls]
    turned = asset.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    turned = turned.crop(turned.getchannel("A").getbbox())
    scale = longest/max(turned.size)
    art = turned.resize(tuple(round(d*scale) for d in turned.size), Image.Resampling.LANCZOS)
    alpha = art.getchannel("A")
    floor = np.asarray(alpha) >= 128
    return art, floor.astype(np.uint8), angle


def position(mask, x, y):
    ah, aw = mask.shape
    if x < 53 or y < 51 or x+aw > W-56 or y+ah > H-54:
        return None
    layer = np.zeros((H,W), np.uint8)
    layer[y:y+ah, x:x+aw] = mask
    return layer


def place(items, rng, mode):
    locations=[]
    masks=[]
    occupied=np.zeros((H,W), np.uint8)
    pair_center = rng.choice([(170,145),(205,375),(390,145),(417,370)])
    for i, (_, mask, _) in enumerate(items):
        ah, aw=mask.shape
        if i == 1 and mode!="separate":
            first_x,first_y=locations[0]
            center_y=first_y+items[0][1].shape[0]//2
            base = masks[0]
            dilated = cv.dilate(base,KERNEL)
            area_a=int(base.sum())
            area_b=int(mask.sum())
            found=False
            for _ in range(9):
                y=center_y-ah//2+rng.randint(-28,28)
                for x in range(first_x+items[0][1].shape[1]+6, first_x+15,-2):
                    if not (53<=x and x+aw<=W-56 and 51<=y and y+ah<=H-54):
                        continue
                    overlap=int((base[y:y+ah,x:x+aw]&mask).sum())
                    contact=overlap==0 and np.any(dilated[y:y+ah,x:x+aw]&mask)
                    light=.055<=overlap/area_a<=.14 and overlap/area_b<=.20
                    if (mode=="contact" and contact) or (mode=="overlap" and light):
                        layer=position(mask,x,y)
                        found=True
                        break
                if found:
                    break
            if not found:
                return None
        else:
            found=False
            neighbors=cv.dilate(occupied,KERNEL,iterations=2)
            for _ in range(145):
                if i==0 and mode!="separate":
                    x,y=pair_center[0]-aw//2,pair_center[1]-ah//2
                else:
                    x,y=rng.randint(53,W-56-aw),rng.randint(51,H-54-ah)
                if np.any(neighbors[y:y+ah,x:x+aw]&mask):
                    continue
                layer=position(mask,x,y)
                found=True
                break
            if not found:
                return None
        locations.append((x,y))
        masks.append(layer)
        occupied |= layer
    # Alternate pair orientation without changing the source assets themselves.
    if rng.random()<.49:
        return locations, masks, True
    return locations, masks, False


def compose(assets, backgrounds, keys, classes, rng, mode):
    items = [prepare(assets[key], cls, rng) for key,cls in zip(keys,classes,strict=True)]
    placed = place(items,rng,mode)
    if placed is None:
        return None
    locations,masks,mirror = placed
    background_id = rng.choice(list(backgrounds))
    brightness = rng.uniform(.90,1.10)
    canvas = ImageEnhance.Brightness(backgrounds[background_id]).enhance(brightness)
    owner = np.zeros((H,W),np.uint8)
    reference_rgb = np.zeros((H,W,3),np.int16)
    opaque_owner = np.zeros((H,W),np.uint8)
    for i,((art, floor, angle),(x,y),mask) in enumerate(zip(items,locations,masks,strict=True),1):
        shadow = Image.fromarray(mask*255).filter(ImageFilter.GaussianBlur(4.5))
        offset = Image.new("L",SIZE)
        offset.paste(shadow,(3,5))
        canvas.paste("black",mask=offset.point(lambda p: round(.18*p)))
        rgb = ImageEnhance.Brightness(art.convert("RGB")).enhance(brightness*rng.uniform(.94,1.06))
        alpha = art.getchannel("A")
        canvas.paste(rgb,(x,y),alpha)
        owner[mask!=0] = i
        opaque_owner[np.asarray(offset)>=16] = 0
        patch = opaque_owner[y:y+art.height,x:x+art.width]
        alpha_arr=np.asarray(alpha)
        patch[alpha_arr>0]=0
        patch[alpha_arr>=248]=i
        reference_rgb[y:y+art.height,x:x+art.width][alpha_arr>=248] = np.asarray(rgb)[alpha_arr>=248]
    if mirror:
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        owner,opaque_owner,reference_rgb = owner[:,::-1],opaque_owner[:,::-1],reference_rgb[:,::-1]
    objects=[]
    for i,(mask,key,cls,location,item) in enumerate(zip(masks,keys,classes,locations,items,strict=True),1):
        visible = owner==i
        bbox=mask_bbox(visible)
        if min(bbox[2:])<24 or visible.sum()<950:
            return None
        occlusion=1-int(visible.sum())/int(mask.sum())
        if occlusion>.16:
            return None
        objects.append(dict(instance=i, asset_id=key, category_id=cls, bbox=bbox,
                            placement_xy=list(location), asset_size=list(item[0].size), rotation_deg=round(item[2],4),
                            visible_pixels=int(visible.sum()), occlusion_fraction=round(occlusion,6)))
    return canvas,owner,opaque_owner,reference_rgb,objects,background_id,brightness,mirror


def main():
    db = Path("backend/storage/bakery.sqlite3").resolve()
    with sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True) as con:
        catalog=[dict(id=id, name=name) for id,name in con.execute("select class_id,name from products order by class_id")]
    assert [c["id"] for c in catalog]==list(range(20))
    exported=list(csv.DictReader(Path("products.csv").read_text(encoding="utf-8-sig").lstrip().splitlines()))
    assert catalog==[dict(id=int(r["class_id"]),name=r["name"]) for r in exported]
    manifest=read(ROOT/"manifest.json")
    base_coco=read(ROOT/"train.coco.json")
    base_ann=defaultdict(list)
    for annot in base_coco["annotations"]:
        base_ann[annot["image_id"]].append(annot)
    base_ids={r["file_name"]:r["id"] for r in base_coco["images"]}
    real={row["id"]:row for row in manifest["real"]}
    held_out=[r for r in real.values() if r["split"]!="train"]
    held_groups={r["group"] for r in held_out}
    candidates=read(ROOT/"mask_candidates.json")
    approved=read(ROOT/"mask_review.json")["selected"]
    source_license=Path("data/bread/README.dataset.txt").read_text(encoding="utf-8-sig")
    assert "License: MIT" in source_license
    assets,pool,provenance={},defaultdict(list),{}
    for key in approved:
        if key in REJECTED_MASKS:
            continue
        entry=candidates[key]
        record=real[entry["source"]]
        cls=entry["class_id"]
        assert record["cls"]==cls and record["split"]=="train" and entry["eligible"] and record["group"] not in held_groups
        assert len(base_ann[base_ids[record["image"]]])==1
        assert base_ann[base_ids[record["image"]]][0]["category_id"]==cls
        src=ROOT/record["image"]
        original=Path(record["source"])
        assert sha(src)==sha(original)==record["sha256"]
        recorded_label=Path(record["label"]).read_text(encoding="utf-8-sig").strip().split()
        assert len(recorded_label)==5 and int(recorded_label[0])==cls
        path=ROOT/"mask_candidates"/f"{key}.png"
        art=Image.open(path).convert("RGBA")
        assert art.getchannel("A").getbbox() is not None
        assets[key]=art.copy()
        pool[cls].append(key)
        provenance[key]=dict(real_id=record["id"], group=record["group"], class_id=cls, source_file=record["source"],
                             source_label=record["label"], source_sha256=record["sha256"], mask_file=path.as_posix(),
                             mask_sha256=sha(path), license=record["license"], source_url=record["source_url"])
    assert set(pool)==set(range(7))
    backgrounds={}
    background_details={}
    for r in manifest["synthetic"]:
        if r["kind"]!="synthetic_background" or int(r["id"].split("_")[-1])%2:
            continue
        path=ROOT/r["image"]
        with Image.open(path) as img:
            backgrounds[r["id"]]=img.convert("RGB").resize(SIZE,Image.Resampling.BICUBIC)
        background_details[r["id"]]=dict(source_file=path.as_posix(), sha256=sha(path), origin=r["background_origin"])
    assert len(backgrounds)==12
    prior_dirs=[Path("../BAKEVISION_synthetic_trays_200/images"), Path("artifacts/rtdetr_dense_tray_pilot_20261120/images")]
    prior_paths=[p for d in prior_dirs for p in sorted(d.glob("*.jpg"))]
    prior_paths += [ROOT/r["image"] for r in manifest["synthetic"] if r["kind"]=="synthetic_tray"]
    prior_paths += [ROOT/r["image"] for r in held_out]
    known_sha=set()
    known_phash=[]
    for path in prior_paths:
        known_sha.add(sha(path))
        with Image.open(path) as img:
            known_phash.append(phash(img))
    for directory in ("images","labels","instance_masks","review","attribution"):
        (OUT/directory).mkdir(exist_ok=False)
    shutil.copyfile("data/bread/README.roboflow.txt",OUT/"attribution/README.roboflow.txt")
    shutil.copyfile("data/bread/README.dataset.txt",OUT/"attribution/README.dataset.txt")
    save("catalog.json",catalog)
    save("source_assets.json",dict(bread_assets=provenance, background_assets=background_details,
                                 rejected_masks=REJECTED_MASKS, checkout_classes=20, source_classes=sorted(pool)))
    rng=random.Random(SEED)
    sizes=SIZES[:]
    rng.shuffle(sizes)
    uses, class_uses = Counter(), Counter()
    rejects=Counter()
    trays=[]
    for index,n in enumerate(sizes,1):
        mode=("contact","overlap","separate","separate")[index%4]
        target_pair=mode!="separate" and index%3!=0
        selection=list(pool)
        if target_pair:
            prefix=[1,1]
        elif n>=5 and index%14==0:
            prefix=[1,1,1]
        else:
            prefix=[]
        for attempt in range(100):
            classes=prefix[:]
            while len(classes)<n:
                candidates=sorted(selection,key=lambda k:(class_uses[k]+4*classes.count(k)+rng.random()*14,k))
                classes.append(candidates[0])
            keys=[]
            for cls in classes:
                options=[p for p in pool[cls] if p not in keys]
                keys.append(min(options,key=lambda p:(uses[p],rng.random())))
            scene=compose(assets,backgrounds,keys,classes,rng,mode)
            if scene is None:
                rejects["placement_or_visibility"]+=1
                continue
            canvas,owner,opaque,ref,objects,background,brightness,mirror=scene
            fingerprint=phash(canvas)
            if any((fingerprint^other).bit_count()<=5 for other in known_phash):
                rejects["near_duplicate"]+=1
                continue
            break
        else:
            raise RuntimeError(f"Could not render scene {index} safely")
        stem=f"tray_{index:03d}"
        image_path=OUT/"images"/f"{stem}.png"
        mask_path=OUT/"instance_masks"/f"{stem}.png"
        canvas.save(image_path)
        Image.fromarray(owner).save(mask_path)
        digest=sha(image_path)
        assert digest not in known_sha
        known_sha.add(digest)
        known_phash.append(fingerprint)
        saved=np.asarray(Image.open(image_path).convert("RGB")).astype(np.int16)
        ids=np.asarray(Image.open(mask_path))
        assert np.array_equal(ids,owner) and set(np.unique(ids))==set(range(n+1))
        assert np.array_equal(saved,np.asarray(canvas).astype(np.int16))
        for o in objects:
            i=o["instance"]
            assert o["bbox"]==mask_bbox(ids==i)
            confirmed=(opaque==i)&(ids==i)
            assert confirmed.sum()>.45*o["visible_pixels"]
            assert np.quantile(np.abs(saved[confirmed]-ref[confirmed]),.95)<=18
            o["source_group"]=provenance[o["asset_id"]]["group"]
            o["verified_opaque_pixels"]=int(confirmed.sum())
            class_uses[o["category_id"]]+=1
            uses[o["asset_id"]]+=1
        trays.append(dict(image=f"images/{stem}.png", mask=f"instance_masks/{stem}.png",sha256=digest,
                          phash=f"{fingerprint:016x}", background_id=background, brightness=round(brightness,4),
                          horizontal_flip=mirror, layout=mode, touching_croissant_pair=target_pair, objects=objects))
    save("composition_manifest.json",dict(seed=SEED, examined_prior_images=len(prior_paths), rejected_attempts=dict(rejects),
                                           asset_uses=dict(uses), images=trays))
    print(dict(images=len(trays), objects=sum(class_uses.values()), classes=dict(class_uses), rejects=dict(rejects)))

if __name__=="__main__":
    main()

