"""Stage the verified BAKEVISION 8-class data without starting training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent
NAMES = ("bagel", "croissant", "custardcreambread", "pizzabread",
         "redbeanbread", "saltbread", "soboro", "whitebread")
BASE_SHA256 = "74b7a77a24d6649fe48b73850de7496a285141577cb7f6754d5fe51047e7997e"


def require(test, message):
    if not test:
        raise ValueError(message)


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def labels_for(boxes, width, height):
    lines = []
    for b in boxes:
        cls = b["category_id"]
        x, y, w, h = b["bbox"]
        require(type(cls) is int and 0 <= cls < len(NAMES), f"Bad class {cls}")
        # Existing real COCO uses floating-point axes. Allow numerical round-off.
        require(w > 0 and h > 0 and x >= -1e-6 and y >= -1e-6 and
                x+w <= width+1e-6 and y+h <= height+1e-6, f"Out of bounds {b}")
        normalized = ((x+w/2)/width, (y+h/2)/height, w/width, h/height)
        lines.append(f"{cls} " + " ".join(f"{a:.10f}" for a in normalized))
    return sorted(lines)


def collate(data, predicate):
    records = [i for i in data["images"] if predicate(i)]
    selected = {r["id"] for r in records}
    labels = defaultdict(list)
    for a in data["annotations"]:
        if a["image_id"] in selected:
            labels[a["image_id"]].append(a)
    require(len(selected) == len(records), "Repeated image ID")
    return records, labels


def prepare(base_path, out):
    with base_path.open("rb") as fh:
        require(hashlib.file_digest(fh, "sha256").hexdigest() == BASE_SHA256, "Unexpected existing A/B ZIP")
    synthetic = read("annotations.coco.json")
    catalog = read("catalog.json")
    mapping = read("yolo_pos_class_map.json")
    require(synthetic["info"]["visual_review_complete"], "Synthetic visual review incomplete")
    require([(c["id"],c["name"]) for c in catalog] ==
            [(c["id"],c["name"]) for c in synthetic["categories"]], "POS class map mismatch")
    require([c["pos_class_id"] for c in mapping] == list(range(20)), "POS map must enumerate all 20 IDs")
    require([c["pos_product"] for c in mapping] == [c["name"] for c in catalog], "POS names mismatch")
    require([c["yolo_class_id"] for c in mapping] == list(range(8))+[None]*12, "Unsupported classes in 8-class map")
    require(tuple(c["yolo_name"] for c in mapping[:8]) == NAMES, "YOLO class names changed")
    manifest = {x["image"]: x for x in read("composition_manifest.json")["images"]}
    records, labels = collate(synthetic, lambda _: True)
    require(len(records) == 200 == len(manifest), "Expected 200 reviewed synthetic images")
    with (ROOT/"image_review.csv").open(encoding="utf-8-sig",newline="") as fh:
        import csv
        reviews = {r["image"]: r for r in csv.DictReader(fh)}
    require(set(reviews) == set(manifest) and all(r["status"]=="train_candidate" for r in reviews.values()),
            "Per-image review ledger is incomplete")

    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    counts,objects = Counter(),Counter()

    def stage(split, file_name, blob, record, lines, origin):
        checksum = hashlib.sha256(blob).hexdigest()
        require(checksum not in seen, f"Duplicate image {file_name}")
        seen.add(checksum)
        with Image.open(io.BytesIO(blob)) as photo:
            require(photo.size == (record["width"],record["height"]), f"Image size mismatch {file_name}")
            photo.verify()
        for group in ("images","labels"):
            (out/split/group).mkdir(parents=True,exist_ok=True)
        with (out/split/"images"/file_name).open("xb") as dst:
            dst.write(blob)
        with (out/split/"labels"/Path(file_name).with_suffix(".txt").name).open("x",encoding="ascii") as dst:
            dst.write("\n".join(lines)+"\n")
        counts[origin] += 1
        objects[origin] += len(lines)

    with ZipFile(base_path) as base:
        for split, target in (("train",1179),("valid",257)):
            data = json.loads(base.read(f"dataset/{split}.coco.json"))
            require({x["id"]:x["name"] for x in data["categories"]} == dict(enumerate(NAMES)), f"{split} mapping mismatch")
            real, by_image = collate(data, lambda r: r["origin"]=="real_single")
            require(len(real)==target, f"Unexpected real {split} image count")
            class_ids=set()
            for r in real:
                path=PurePosixPath(r["file_name"])
                require(path.parts == (split,"images",path.name), f"Unexpected path {path}")
                annotations=by_image[r["id"]]
                require(len(annotations)==1, f"Expected a single real instance {path}")
                class_ids.add(annotations[0]["category_id"])
                stage("train" if split=="train" else "val",path.name,base.read("dataset/"+path.as_posix()),
                      r,labels_for(annotations,r["width"],r["height"]),f"real_{split}")
            require(class_ids==set(range(8)), f"Missing real {split} classes")
    for r in records:
        path=PurePosixPath(r["file_name"])
        require(path.parts==("images",path.name),f"Unexpected synthetic path {path}")
        blob=(ROOT/Path(path.as_posix())).read_bytes()
        require(hashlib.sha256(blob).hexdigest()==manifest[path.as_posix()]["sha256"],f"Image hash mismatch {path}")
        lines=labels_for(labels[r["id"]],r["width"],r["height"])
        supplied=sorted((ROOT/"labels"/Path(path.name).with_suffix(".txt").name).read_text().splitlines())
        require(lines==supplied and 3<=len(lines)<=8,f"Label disagreement {path}")
        stage("train",path.name,blob,r,lines,"synthetic_train")
    require(counts=={"real_train":1179,"real_valid":257,"synthetic_train":200}, "Split size mismatch")
    require(objects=={"real_train":1179,"real_valid":257,"synthetic_train":1100}, "Object counts mismatch")
    template=(ROOT/"data.yaml").read_text(encoding="utf-8")
    (out/"data.yaml").write_text(template.replace('path: "."', "path: "+json.dumps(out.resolve().as_posix()),1),encoding="utf-8")
    info=dict(images=dict(counts),objects=dict(objects),test_staged=False,train_total=1379,val_total=257)
    (out/"preflight.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prepare(args.base_zip,args.output)

