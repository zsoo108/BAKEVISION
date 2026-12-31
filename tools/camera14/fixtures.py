"""Build local camera test clips. Never use the labels to crop the input image."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/yolo11n_bread14_spaced_20261231/run_01/manifest.json"
EXTRA = ROOT / "experiments/bread6_trays_20261231/dataset/manifest.json"
WIDTH, HEIGHT = 960, 720


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_clip(dest, name, rows, *, moving=False):
    # Place whole held-out photographs on a neutral frame, preserving aspect ratio.
    frame = np.full((HEIGHT, WIDTH, 3), 210, dtype=np.uint8)
    truth = []
    cols = 2 if len(rows) > 1 else 1
    width, height = WIDTH // cols, HEIGHT // cols
    for index, (row, boxes) in enumerate(rows):
        src = ROOT / row["path"]
        if hashlib.sha256(src.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError("Test image changed")
        with Image.open(src) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        scale = min(width / image.width, height / image.height)
        w, h = round(scale * image.width), round(scale * image.height)
        x, y = index % cols * width + (width - w) // 2, index // cols * height + (height - h) // 2
        frame[y:y+h, x:x+w] = cv2.resize(np.asarray(image), (w, h), interpolation=cv2.INTER_AREA)
        for a, b, c, d in boxes:
            truth.append(dict(class_id=row["class_id"], box=[x+w*a, y+h*b, x+w*c, y+h*d]))
    pixels = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420).tobytes()
    with (dest / (name + ".y4m")).open("xb") as stream:
        stream.write(f"YUV4MPEG2 W{WIDTH} H{HEIGHT} F12:1 Ip A1:1 C420jpeg\n".encode("ascii"))
        for t in range(60 if moving else 3):
            offset = round(180 * np.sin(t * np.pi / 6)) if moving and t < 24 else 0
            if offset:
                shifted = cv2.warpAffine(frame, np.float32([[1, 0, offset], [0, 1, 0]]),
                                         (WIDTH, HEIGHT), borderValue=(210, 210, 210))
                stream.write(b"FRAME\n" + cv2.cvtColor(shifted, cv2.COLOR_RGB2YUV_I420).tobytes())
            else:
                stream.write(b"FRAME\n" + pixels)
    return dict(name=name, truth=truth)


def prepare_motion(dest):
    # These scenes are for shutter and count checks. Some labels describe only one
    # representative object, so avoid scoring unlabelled neighbors as false positives.
    manifest = read(ROOT / 'experiments/clip_cpu_bread14_round3_20261130/object_manifest.json')
    records = [r for r in manifest if r['split'] == 'test']
    dest.mkdir(parents=True, exist_ok=False)
    cases = []
    for key, expected in [('33803961', 1), ('111627414', 1), ('2167434', None), ('120321977', 2)]:
        row, = [r for r in records if key in Path(r['path']).stem]
        image = dict(path=row['path'], image_sha256=row['sha256'])
        case = make_clip(dest, 'motion-' + key, [(image, [])], moving=True)
        cases.append(dict(case, expected_count=expected, class_id=row['class_id']))
    (dest / 'cases.json').write_text(json.dumps(cases, indent=2), encoding='utf8')


def prepare(dest, *, challenge=False):
    if challenge:
        dest.mkdir(parents=True, exist_ok=False)
        return prepare_trays(dest, [], 'challenge')
    sources = read(SOURCE)["sources"]
    seen = {row["sha256"] for row in sources if row["split"] != "test"}
    first = {}
    for row in sources:
        if row["split"] == "test":
            if row["sha256"] in seen:
                raise ValueError("Overlapping source splits")
            first.setdefault(row["class_id"], row)
    ids = sorted(first)
    if ids != [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 17, 19]:
        raise ValueError("Unexpected class mapping")
    dest.mkdir(parents=True, exist_ok=False)
    fixtures = []
    for group in (ids[:4], ids[4:8], ids[8:11], ids[11:]):
        rows = [(first[c], [first[c]["box"]]) for c in group]
        fixtures.append(make_clip(dest, "panel-" + str(group[0]), rows))
    prepare_trays(dest, fixtures, 'test')


def prepare_trays(dest, fixtures, split):
    for row in read(EXTRA)["records"]:
        if row["split"] != split:
            continue
        boxes = [[v / size for v, size in zip(box, (row["width"], row["height"]) * 2)]
                 for box in row["boxes"]]
        source = dict(path=row["source"], image_sha256=row["sha256"], class_id=row["class_id"])
        fixtures.append(make_clip(dest, "tray-" + row["id"], [(source, boxes)]))
    (dest / "cases.json").write_text(json.dumps(fixtures, indent=2), encoding="utf8")
    print(len(fixtures), "camera inputs for", split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--challenge", action="store_true", help="Only the separate muffin and melon bread cases")
    inputs.add_argument("--motion", action="store_true", help="Two seconds moving followed by three seconds still")
    args = parser.parse_args()
    if args.motion:
        prepare_motion(args.dest)
    else:
        prepare(args.dest, challenge=args.challenge)
