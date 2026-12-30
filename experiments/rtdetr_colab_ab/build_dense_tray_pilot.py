"""Produce 100 train-only synthetic trays without editing the v1 dataset."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from scripts.synthetic_tray_pilot import SIZE, render_tray


SOURCE = Path("artifacts/rtdetr_bread_dataset_v1")
REFERENCE = (1, 1.24, .91, 1.43, .89, 1.05, .94)
SIZES = [2]*6 + [3]*7 + [4]*7 + [5]*15 + [6]*15 + [7]*25 + [8]*25
KERNEL = np.ones((5, 5), np.uint8)


def read(name):
    return json.loads((SOURCE/name).read_text(encoding="utf-8-sig"))


def fingerprint(image):
    return int(str(imagehash.phash(image)), 16)


def prepare_asset(asset, cls, rng):
    turned = asset.rotate(rng.uniform(-42, 42), resample=Image.Resampling.BICUBIC, expand=True)
    turned = turned.crop(turned.getchannel("A").getbbox())
    longest = min(141, 106*REFERENCE[cls]*rng.uniform(.8, 1.22))
    scale = longest/max(turned.size)
    resized = turned.resize(tuple(round(d*scale) for d in turned.size), Image.Resampling.LANCZOS)
    mask = np.asarray(resized.getchannel("A")) >= 128
    return resized, mask


def place_pair(a, b, first, second, mode):
    # Search the relative offset using actual silhouettes, rather than box IoU.
    x, y = first
    base = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    ah, aw = a.shape
    bh, bw = b.shape
    base[y:y+ah, x:x+aw] = a
    dilated = cv2.dilate(base, KERNEL)
    for bx in range(second[0]+5, x+11, -1):
        by = second[1]
        overlap = np.count_nonzero(base[by:by+bh, bx:bx+bw] & b)
        if mode == "contact" and overlap == 0 and np.any(dilated[by:by+bh, bx:bx+bw] & b):
            return bx, by
        if mode == "occlusion" and .06 <= overlap/a.sum() <= .16 and overlap/b.sum() <= .22:
            return bx, by
    return None


def scene(index, n, rng, pool, assets, uses):
    mode = ("contact", "occlusion", "separate", "separate")[index % 4]
    if index % 9 == 0 and n <= 6:
        cls = (index//9) % 7
        classes = [cls]*n if len(pool[cls]) >= n else rng.choices(range(7), k=n)
    elif n >= 5 and index % 3 == 0:
        classes = [1, 1, 1] + rng.choices([0, 2, 3, 4, 5, 6, 4], k=n-3)
    else:
        classes = rng.sample(range(7), min(7, n)) + ([4] if n == 8 else [])
        rng.shuffle(classes)

    keys = []
    for cls in classes:
        candidates = [key for key in pool[cls] if key not in keys]
        if not candidates:
            return None
        keys.append(min(candidates, key=lambda key: (uses[key], rng.random())))
    items = [prepare_asset(assets[key], cls, rng) for key, cls in zip(keys, classes)]
    cells = [(103+169*c, 150+221*r) for r in range(2) for c in range(4)]
    if mode == "separate":
        rng.shuffle(cells)
    else:
        tail = cells[2:]
        rng.shuffle(tail)
        cells[2:] = tail
    positions = [(x-asset.width//2+rng.randint(-6,6), y-asset.height//2+rng.randint(-12,12))
                 for (x,y),(asset,_) in zip(cells,items)]
    if mode != "separate":
        moved = place_pair(items[0][1], items[1][1], positions[0], positions[1], mode)
        if moved is None:
            return None
        positions[1] = moved
    masks = []
    canvas = render_tray(rng, rng.randrange(60))
    for (asset, mask), (x,y) in zip(items,positions):
        if x < 47 or y < 40 or x+asset.width > SIZE[0]-48 or y+asset.height > SIZE[1]-45:
            return None
        full = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        full[y:y+asset.height, x:x+asset.width] = mask
        masks.append(full)
        shadow = Image.new("L", SIZE)
        shadow.paste(Image.fromarray(mask.astype(np.uint8)*255), (x+3,y+5))
        canvas.paste("black", mask=shadow.filter(ImageFilter.GaussianBlur(4)).point(lambda v: round(v*.22)))
        rgb = ImageEnhance.Brightness(asset.convert("RGB")).enhance(rng.uniform(.88,1.12))
        canvas.paste(rgb, (x,y), asset.getchannel("A"))
    objects = []
    covered = np.zeros_like(masks[0])
    for key, cls, mask in reversed(list(zip(keys,classes,masks))):
        visible = mask & (1-covered)
        visible_count = int(visible.sum())
        hidden = 1-visible_count/int(mask.sum())
        if hidden > .16 or visible_count < 900:
            return None
        ys, xs = np.where(visible)
        x,y = int(xs.min()),int(ys.min())
        box = [x,y,int(xs.max())+1-x,int(ys.max())+1-y]
        fraction = box[2]*box[3]/(SIZE[0]*SIZE[1])
        if not (.005 <= fraction <= .10):
            return None
        objects.append(dict(mask=key, cls=cls, bbox=box, visible_pixels=visible_count, occlusion_fraction=hidden))
        covered |= mask
    overlaps = any(np.any(a & b) for i,a in enumerate(masks) for b in masks[i+1:])
    dilated = [cv2.dilate(mask,KERNEL) for mask in masks]
    contact = any(not np.any(a & b) and np.any(dilated[i] & b)
                  for i,a in enumerate(masks) for b in masks[i+1:])
    if overlaps != (mode == "occlusion") or (mode == "contact" and not contact):
        return None
    return canvas, list(reversed(objects)), contact, overlaps


def build(out):
    rng = random.Random(20261120)
    manifest = read("manifest.json")
    real = {row["id"]:row for row in manifest["real"]}
    held_out = [r for r in real.values() if r["split"] != "train"]
    held_groups = {r["group"] for r in held_out}
    candidates = read("mask_candidates.json")
    pool, assets, provenance = defaultdict(list), {}, {}
    for key in read("mask_review.json")["selected"]:
        entry = candidates[key]
        original = real[entry["source"]]
        cls = entry["class_id"]
        if not entry["eligible"] or original["split"] != "train" or original["group"] in held_groups or original["cls"] != cls:
            raise ValueError(f"Invalid approved source: {key}")
        if cls not in range(7):
            continue
        with Image.open(SOURCE/"mask_candidates"/f"{key}.png") as raw:
            assets[key] = raw.convert("RGBA")
        pool[cls].append(key)
        provenance[key] = original["id"], original["group"]

    existing = [r["phash"] for r in held_out]
    exact = {r["sha256"] for r in held_out}
    for row in manifest["synthetic"]:
        path = SOURCE/row["image"]
        with Image.open(path) as image:
            existing.append(fingerprint(image))
        exact.add(hashlib.sha256(path.read_bytes()).hexdigest())

    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    (out/"labels").mkdir()
    uses, rejects, records = Counter(), Counter(), []
    chosen = {0,5,11,20,25,37,50,53,62,75,86,97}
    sheet = Image.new("RGB",(1000,6*205),"#22262a")
    thumb_id = 0
    for index,n in enumerate(SIZES):
        for _ in range(150):
            candidate = scene(index,n,rng,pool,assets,uses)
            if candidate is None:
                rejects["geometry_or_mask"] += 1
                continue
            canvas, objects, contact, overlaps = candidate
            digest = fingerprint(canvas)
            if any((digest ^ old).bit_count() <= 5 for old in existing):
                rejects["near_duplicate"] += 1
                continue
            break
        else:
            raise RuntimeError(f"Could not place tray {index}")
        stem = f"dense_{index:03d}"
        path = out/"images"/f"{stem}.jpg"
        canvas.save(path,quality=94)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as saved:
            hash_saved = fingerprint(saved)
            if saved.size != SIZE or sha in exact or any((hash_saved ^ old).bit_count() <= 5 for old in existing):
                raise ValueError(f"Rendered file failed duplicate or size check: {stem}")
        existing.append(hash_saved)
        exact.add(sha)
        lines = []
        for obj in objects:
            key = obj["mask"]
            obj["source"], obj["group"] = provenance[key]
            uses[key] += 1
            x,y,w,h = obj["bbox"]
            lines.append(f'{obj["cls"]} {(x+w/2)/SIZE[0]:.9f} {(y+h/2)/SIZE[1]:.9f} {w/SIZE[0]:.9f} {h/SIZE[1]:.9f}')
        label = out/"labels"/f"{stem}.txt"
        label.write_text("\n".join(lines)+"\n",encoding="ascii")
        for line,obj in zip(label.read_text().splitlines(),objects,strict=True):
            cls,cx,cy,w,h = map(float,line.split())
            decoded = [(cx-w/2)*SIZE[0],(cy-h/2)*SIZE[1],w*SIZE[0],h*SIZE[1]]
            assert cls == obj["cls"] and all(abs(a-b)<1e-5 for a,b in zip(decoded,obj["bbox"]))
        records.append(dict(id=stem, split="train", sha256=sha, contact=contact, overlap=overlaps, objects=objects))
        if index in chosen:
            overlay = canvas.copy()
            draw = ImageDraw.Draw(overlay)
            for obj in objects:
                x,y,w,h = obj["bbox"]
                draw.rectangle((x,y,x+w-1,y+h-1),outline="#23ff90",width=3)
                draw.text((x+3,y+3),str(obj["cls"]),fill="white",stroke_width=1,stroke_fill="black")
            x,y = (thumb_id%2)*500,(thumb_id//2)*205
            ImageDraw.Draw(sheet).text((x+6,y+3),f"{stem} | {n} objects | contact={contact} overlap={overlaps}",fill="white")
            for i,im in enumerate((canvas,overlay)):
                sheet.paste(im.resize((246,184)),(x+i*249,y+19))
            thumb_id += 1
    assert len(records) == 100 and [len(r["objects"]) for r in records] == SIZES
    summary = dict(images=len(records), by_size=Counter(SIZES),
                   classes=Counter(o["cls"] for r in records for o in r["objects"]),
                   contact=sum(r["contact"] for r in records), overlap=sum(r["overlap"] for r in records),
                   croissant_three_plus=sum(sum(o["cls"]==1 for o in r["objects"])>=3 for r in records),
                   single_class=sum(len({o["cls"] for o in r["objects"]})==1 for r in records),
                   maximum_occlusion=max(o["occlusion_fraction"] for r in records for o in r["objects"]),
                   available_masks=len(assets), used_masks=len(uses), maximum_mask_reuse=max(uses.values()),
                   rejected_attempts=rejects, comparison_phash_distance=5)
    (out/"manifest.json").write_text(json.dumps(dict(summary=summary, trays=records),indent=2),encoding="utf-8")
    sheet.save(out/"sample_comparison.png")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
