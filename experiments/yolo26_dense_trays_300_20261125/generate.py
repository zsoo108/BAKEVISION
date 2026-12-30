"""Generate train-only dense trays from the previously approved RGBA cutouts."""
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "synthetic_tray_train_200"
BASE = Path("artifacts/rtdetr_bread_dataset_v1")
EVAL = Path("experiments/bplusplus_public_eval")
NAMES = ("bagel", "croissant", "custardcreambread", "pizzabread",
         "redbeanbread", "saltbread", "soboro", "whitebread")
W, H = 720, 540
SIZE = (W, H)
SEED = 261125
NEAR = 10
CONTACT = 2
REJECTED_ASSETS = {"1-0": "Held back to use a six-mask croissant pool; no failure attributed to this mask."}

spec = importlib.util.spec_from_file_location("previous_generator", PREVIOUS / "generate.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
read, sha, phash, bbox = previous.read, previous.sha, previous.phash, previous.mask_bbox


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def inputs():
    old = read(PREVIOUS / "source_assets.json")
    manifest = read(BASE / "manifest.json")
    records = {r["id"]: r for r in manifest["real"]}
    held = [r for r in records.values() if r["split"] != "train"]
    groups = {r["group"] for r in held}
    evaluation = read(EVAL / "evaluation_manifest.json")["samples"]
    independent = [EVAL / r["path"] for r in evaluation]
    for p, r in zip(independent, evaluation, strict=True):
        assert sha(p) == r["sha256"]
    independent_hashes = set(map(sha, independent))
    held_files = [BASE / r["image"] for r in held]
    held_prints = []
    for path in held_files + independent:
        with Image.open(path) as im:
            held_prints.append(phash(im))

    assets, pool = {}, defaultdict(list)
    for key, asset in old["bread_assets"].items():
        if key in REJECTED_ASSETS:
            continue
        row = records[asset["real_id"]]
        cls = asset["class_id"]
        assert row["split"] == "train" and row["cls"] == cls and row["group"] == asset["group"]
        assert row["group"] not in groups and row["sha256"] not in independent_hashes
        source = BASE / row["image"]
        assert sha(source) == sha(Path(asset["source_file"])) == asset["source_sha256"] == row["sha256"]
        assert int(Path(asset["source_label"]).read_text(encoding="utf-8-sig").split()[0]) == cls
        with Image.open(source) as im:
            signature = phash(im)
        assert all((signature ^ other).bit_count() > 5 for other in held_prints)
        path = Path(asset["mask_file"])
        assert sha(path) == asset["mask_sha256"]
        with Image.open(path) as im:
            assets[key] = im.convert("RGBA")
        pool[cls].append(key)

    backgrounds = {}
    for key, asset in old["background_assets"].items():
        path = Path(asset["source_file"])
        assert sha(path) == asset["sha256"]
        with Image.open(path) as im:
            backgrounds[key] = im.convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)

    prior = [BASE / r["image"] for r in manifest["synthetic"]]
    prior += list((PREVIOUS / "images").glob("*.png"))
    prior += list(Path("artifacts/rtdetr_dense_tray_pilot_20261120/images").glob("*.jpg"))
    prior += list(Path("artifacts/rtdetr_synthetic_tray_pilot/images").glob("*.jpg"))
    signatures = held_prints[:]
    for path in prior:
        with Image.open(path) as im:
            signatures.append(phash(im))
    return assets, pool, backgrounds, old, signatures, len(held_files), len(prior)


def camera_and_lighting(rng):
    # Map the tray and every mask with the same projective transform.
    a, b = rng.uniform(-14, 15), rng.uniform(-12, 13)
    depth = rng.choice((-1, 1)) * rng.uniform(0, 28)
    drop = rng.uniform(0, 14)
    corners = np.float32([[a+depth, b+drop], [W-1+a-depth, b],
                          [W-1-a+depth, H-1-b-drop], [-a-depth, H-1-b]])
    transform = cv.getPerspectiveTransform(np.float32([[0, 0], [W-1, 0], [W-1, H-1], [0, H-1]]), corners)
    light = rng.uniform(.90, 1.10)
    slope = rng.uniform(-.14, .14)
    return transform, light, slope


def sprite(asset, cls, rng, scene_scale, size_factor):
    art, _, angle = previous.prepare(asset, cls, rng)
    factor = scene_scale * size_factor
    art = art.resize(tuple(round(x*factor) for x in art.size), Image.Resampling.LANCZOS)
    return art, np.asarray(art.getchannel("A")) >= 128, angle


def place(sprites, mode, rng):
    locations, full_masks = [], []
    occupied = np.zeros((H, W), np.uint8)
    for i, (_, mask, _) in enumerate(sprites):
        ah, aw = mask.shape
        if i == 1 and mode != "free":
            ax, ay = locations[0]
            ar, ac = sprites[0][1].shape
            cx, cy = ax + ac/2, ay + ar/2
            phase = rng.uniform(0, 2*np.pi)
            anchor = full_masks[0]
            distance = cv.distanceTransform((~anchor).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)
            a_size, m_size = int(anchor.sum()), int(mask.sum())
            candidates = ((round(cx + np.cos(theta)*dist - aw/2),
                           round(cy + np.sin(theta)*dist - ah/2))
                          for theta in [phase, *[phase+rng.uniform(-np.pi,np.pi) for _ in range(16)]]
                          for dist in range(round((max(ar,ac)+max(aw,ah))/2)+16, 21, -1))
        else:
            margin_x, margin_y = (110, 93) if i == 0 and mode != "free" else (54, 52)
            candidates = ((rng.randint(margin_x, W-margin_x-aw), rng.randint(margin_y, H-margin_y-ah)) for _ in range(180))
        avoid = cv.dilate(occupied, np.ones((7, 7), np.uint8))
        for x, y in candidates:
            if not (53 <= x <= W-54-aw and 51 <= y <= H-52-ah):
                continue
            region = np.s_[y:y+ah, x:x+aw]
            if i == 1 and mode != "free":
                n = int((anchor[region] & mask).sum())
                if mode == "occlusion":
                    ok = .055 <= n/a_size <= .19 and n/m_size <= .22
                else:
                    gap = float(distance[region][mask].min())
                    ok = n == 0 and (gap <= 2 if mode == "contact" else 5 <= gap <= 9)
            else:
                ok = not np.any(avoid[region] & mask)
            if ok:
                layer = np.zeros((H, W), bool)
                layer[region] = mask
                occupied |= layer
                locations.append((x, y))
                full_masks.append(layer)
                break
        else:
            return None
    return locations, full_masks


def render(sprites, placed, background, transform, light, slope):
    loc, masks = placed
    union = np.maximum.reduce(masks).astype(np.uint8)*255
    shadow = Image.fromarray(union).filter(ImageFilter.GaussianBlur(4))
    offset = Image.new("L", SIZE)
    offset.paste(shadow, (3, 5))
    canvas = background.copy()
    canvas.paste("black", mask=offset.point(lambda p: round(.21*p)))
    for (art, _, _), pos in zip(sprites, loc, strict=True):
        canvas.paste(art.convert("RGB"), pos, art.getchannel("A"))
    pixels = cv.warpPerspective(np.asarray(canvas), transform, SIZE, flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
    pixels = np.clip(pixels*(light+np.linspace(-slope, slope, W)[None,:,None]), 0, 255).astype(np.uint8)
    warped = [cv.warpPerspective(mask.astype(np.uint8), transform, SIZE, flags=cv.INTER_NEAREST).astype(bool) for mask in masks]
    owner = np.zeros((H, W), np.uint8)
    for instance, mask in enumerate(warped, 1):
        owner[mask] = instance
    return Image.fromarray(pixels), warped, owner


def scene_plan(rng):
    counts = [2]*30 + [3]*35 + [4]*35 + [5]*50 + [6]*50 + [7]*50 + [8]*50
    modes = ([("contact", "croissant")]*80 + [("occlusion", "croissant")]*65 +
             [("near", "croissant")]*55 + [("contact", "mixed")]*40 +
             [("occlusion", "mixed")]*25 + [("free", "mixed")]*35)
    rng.shuffle(counts)
    rng.shuffle(modes)
    return zip(counts, modes, strict=True)


def annotate(image, row):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for r in row["objects"]:
        x,y,w,h = r["bbox"]
        color = "#27e5f7" if r["category_id"] == 1 else "#ffcf5c"
        draw.rectangle((x,y,x+w-1,y+h-1), outline=color, width=2)
        draw.text((x+2,y+2), f'{r["instance"]}:{r["category_id"]}', fill=color,
                  stroke_width=2, stroke_fill="black")
    return image


def main():
    assets, pool, backgrounds, old, signatures, held_count, prior_count = inputs()
    rng = random.Random(SEED)
    uses, class_uses, failures = Counter(), Counter(), Counter()
    for folder in ("images", "instance_masks", "review", "attribution"):
        (OUT / folder).mkdir(exist_ok=False)
    trays = []
    background_ids = list(backgrounds)*25
    rng.shuffle(background_ids)
    base_provenance = old["bread_assets"]
    for index, ((n, (mode, pair)), bg) in enumerate(zip(scene_plan(rng), background_ids, strict=True), 1):
        for _ in range(140):
            others = [k for k in pool if k != 1]
            classes = [1,1] if pair == "croissant" else [1,rng.choice(others)]
            if n >= 3 and pair == "croissant" and index % 3 == 0:
                classes.append(1)
            if n >= 4 and index % 3 == 1:
                classes += [rng.choice(others)] if len(classes) < n else []
            while len(classes)<n:
                choices = others if mode=="free" and index%3==0 else list(pool)
                classes.append(min(choices,key=lambda c: class_uses[c]+7*classes.count(c)+rng.uniform(0,45)))
            keys = []
            for cls in classes:
                keys.append(min((key for key in pool[cls] if key not in keys),
                                key=lambda key: uses[key]+rng.uniform(0,8)))
            scene_scale = rng.uniform(.90,1.14)*(0.90 if n >= 7 else 1)
            variation = index % 4 == 0
            sprites = [sprite(assets[key], cls, rng, scene_scale,
                              [.88,1.15][i%2] if variation else 1)
                       for i,(key,cls) in enumerate(zip(keys,classes,strict=True))]
            placed = place(sprites,mode,rng)
            if placed is None:
                failures["placement"] += 1
                continue
            transform,light,slope = camera_and_lighting(rng)
            image,masks,owner = render(sprites,placed,backgrounds[bg],transform,light,slope)
            objects = []
            for i,(key,cls,mask,art) in enumerate(zip(keys,classes,masks,sprites,strict=True),1):
                visible = owner==i
                area = int(visible.sum())
                full = int(mask.sum())
                if area<850 or full==0:
                    break
                box = bbox(visible)
                hidden = 1-area/full
                if hidden>.20 or min(box[2:])<25 or np.any(mask[[0,-1],:]) or np.any(mask[:,[0,-1]]):
                    break
                objects.append(dict(instance=i,category_id=cls,asset_id=key,
                                    source_group=base_provenance[key]["group"],bbox=box,
                                    visible_pixels=area,occlusion_fraction=round(hidden,6),
                                    rotation_deg=round(art[2],4),placement_xy=placed[0][i-1]))
            gap = None
            if mode in {"contact","near"}:
                if not np.any(masks[0]&masks[1]):
                    dist = cv.distanceTransform((~masks[0]).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)
                    gap = float(dist[masks[1]].min())
            if (len(objects)!=n or
                (mode=="occlusion" and objects[0]["occlusion_fraction"]<.045) or
                (mode=="contact" and (gap is None or gap>CONTACT+1)) or
                (mode=="near" and (gap is None or not 3<gap<=NEAR+1))):
                failures["post_warp_visibility_or_gap"] += 1
                continue
            signature = phash(image)
            if any((signature^x).bit_count()<=5 for x in signatures):
                failures["perceptual_duplicate"] += 1
                continue
            break
        else:
            raise RuntimeError(f"Could not safely place tray {index} ({mode}, {pair}, {n})")
        signatures.append(signature)
        stem = f"dense_tray_{index:03d}"
        target = OUT/"images"/(stem+".jpg")
        image.save(target,quality=95,subsampling=0)
        Image.fromarray(owner).save(OUT/"instance_masks"/(stem+".png"))
        for o in objects:
            uses[o["asset_id"]] += 1
            class_uses[o["category_id"]] += 1
        trays.append(dict(image=target.name,sha256=sha(target),phash=f"{signature:016x}",background=bg,
                          mode=mode,pair=pair,projective_matrix=transform.tolist(),
                          lighting=[light,slope],gap_px=gap,objects=objects))
        if index%50==0:
            print(index,dict(failures),flush=True)
    write("manifest.json", {"seed":SEED,"prior_images_scanned":prior_count,"held_out_images_scanned":held_count,
                            "rejected_attempts":dict(failures),"asset_usage":dict(uses),"images":trays})
    write("source_assets.json", {"bread_assets":{k:base_provenance[k] for k in uses},
                                  "background_assets":old["background_assets"],"additionally_excluded":REJECTED_ASSETS})
    for name in ("README.dataset.txt", "README.roboflow.txt"):
        (OUT/"attribution"/name).write_bytes((PREVIOUS/"attribution"/name).read_bytes())
    for start in range(0,len(trays),30):
        sheet = Image.new("RGB",(5*236,6*192),"#eeeeee")
        draw = ImageDraw.Draw(sheet)
        for slot,row in enumerate(trays[start:start+30]):
            x, y = slot%5*236, slot//5*192
            with Image.open(OUT/"images"/row["image"]) as im:
                rendered = annotate(im,row)
            with Image.open(OUT/"images"/row["image"]) as im:
                sheet.paste(im.resize((115,86),Image.Resampling.LANCZOS),(x,y))
            sheet.paste(rendered.resize((115,86),Image.Resampling.LANCZOS),(x+116,y))
            sheet.paste(rendered.resize((232,174),Image.Resampling.LANCZOS).crop((0,45,232,133)),(x,y+86))
            draw.text((x+2,y+174),f'{row["image"][11:14]} {row["pair"]} {row["mode"]} n={len(row["objects"])}',fill="black")
        sheet.save(OUT/"review"/f"{start//30+1:02d}.jpg",quality=87)


if __name__ == "__main__":
    cv.setNumThreads(1)
    main()

