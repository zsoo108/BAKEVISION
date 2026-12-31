"""Audit source history, then export reviewed labels without touching the originals."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

from PIL import Image
from annotations import HOLD, LABELS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / HERE.name
OLD = ROOT / "data/bread20_intake_20261130"
R5 = HERE.with_name("yolo11n_bread14_round5_20261130")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD))
from backend.catalog import ACTIVE_CLASSES
from review_intake import canonical, fingerprint, group_of


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    catalog = sorted(ACTIVE_CLASSES)
    with (R5 / "class_mapping.csv").open(encoding="utf-8-sig") as f:
        mapping = list(csv.DictReader(f))
    with (ROOT / "products.csv").open(encoding="utf-8-sig") as f:
        names = {int(p["class_id"]): p["name"] for p in csv.DictReader(s for s in f if s.strip())}
    assert [(int(p["yolo_class_id"]), int(p["catalog_class_id"]), p["product"]) for p in mapping] == [
        (i, c, names[c]) for i, c in enumerate(catalog)]
    audit = read(R5 / "data_audit.json")
    prior = read(HERE.with_name("clip_cpu_bread14_round3_20261130") / "object_manifest.json")
    prior += audit["records"] + read(R5 / "supplemental_boxes.json")
    previously_used = {r["sha256"] for r in audit["records"] + audit["independent_trays"] if "sha256" in r}
    baseline = read(OLD / "baseline_index.json")
    intake = read(OLD / "intake_manifest.json")
    archive = {r["id"]: r for r in read(OLD / "commons_tray_candidates.json") + intake}
    known = dict(baseline["files"])
    for r in intake:
        known[r["sha256"]] = (r["saved_path"], *fingerprint(ROOT / r["saved_path"]))
    groups, records = {}, []
    assert len({r[0] for r in LABELS}) == len(LABELS)
    for key, cid, split, condition, boxes in LABELS:
        assert cid in (8, 11, 12, 13, 17, 19) and key not in HOLD
        if key in archive:
            meta = archive[key]
            path = ROOT / meta["saved_path"] if "saved_path" in meta else OLD / meta["stage_path"]
        else:
            path = RAW / (key + ".jpg")
            meta = read(RAW / (key + ".json"))
        assert meta["id"] == key and meta["class_id"] in (cid, -1)
        assert meta["source_url"] and meta["author"] and meta["license_url"]
        assert meta["license"].startswith(("CC BY", "CC0"))
        with Image.open(path) as img:
            w, h = img.size
            assert img.getexif().get(274, 1) == 1
            img.verify()
        assert len(set(boxes)) == len(boxes) and boxes
        assert all(0 <= x < r <= w and 0 <= y < b <= h for x, y, r, b in boxes)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == meta.get("sha256", sha) and sha not in previously_used, key
        group = group_of(meta)
        role = "evaluation" if split in ("test", "challenge") else split
        assert groups.setdefault(group, role) == role
        history = {r["split"] for r in prior if r.get("sha256") == sha or
                   r.get("group") == group or (r.get("author") and group_of(r) == group)}
        if role == "evaluation":
            assert not history and group not in baseline["groups"] and key not in archive
            assert group not in {group_of(r) for r in intake}
        elif role == "candidate":
            assert history <= {"train"} and not any(group_of(r) == group and r["kind"] == "eval" for r in intake)
        ph, dh = fingerprint(path)
        assert canonical(meta["source_url"]) not in baseline["source_ids"]
        for old_sha, (name, p, d) in known.items():
            if key in archive and old_sha == sha and name == path.relative_to(ROOT).as_posix():
                continue
            distance = (ph ^ p).bit_count()
            assert old_sha != sha and distance > 5 and (distance > 9 or (dh ^ d).bit_count() > 4), (key, name)
        known[sha] = (path.relative_to(ROOT).as_posix(), ph, dh)
        records.append(dict(id=key, class_id=cid, yolo_id=catalog.index(cid), product=names[cid],
                            split=split, condition=condition, width=w, height=h, boxes=boxes,
                            source=path.relative_to(ROOT).as_posix(), sha256=sha,
                            origin="archive" if key in archive else "commons", group=group,
                            prior_splits=sorted(history), **{k:meta.get(k) for k in
                            ("author", "source_url", "download_url", "license", "license_url", "title")}))
    assert {r["class_id"] for r in records if r["split"] == "test"} == set(catalog[8:])
    out = HERE / "dataset"
    out.mkdir()
    for row in records:
        folder = out / row["split"] / "labels"
        folder.mkdir(parents=True, exist_ok=True)
        w, h = row["width"], row["height"]
        lines = [f"{row['yolo_id']} {(x+r)/(2*w):.8f} {(y+b)/(2*h):.8f} {(r-x)/w:.8f} {(b-y)/h:.8f}\n"
                 for x, y, r, b in row["boxes"]]
        (folder / (row["id"] + ".txt")).write_text("".join(lines), encoding="ascii")
    labelled = {r["id"] for r in records}
    skipped = {f.stem: HOLD.get(f.stem, "Not selected after visual review") for f in RAW.glob("*.jpg")
               if f.stem not in labelled}
    write(out / "manifest.json", dict(mapping=mapping, records=records, excluded=skipped))
    with (out / "credits.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "product", "split", "boxes", "author", "title", "source", "license", "terms"])
        for r in records:
            writer.writerow([r["id"], r["product"], r["split"], len(r["boxes"]), r["author"],
                             r["title"], r["source_url"], r["license"], r["license_url"]])
    print("images", Counter(r["split"] for r in records), Counter(r["origin"] for r in records))
    print("boxes", Counter(r["split"] for r in records for _ in r["boxes"]))


if __name__ == "__main__":
    main()
