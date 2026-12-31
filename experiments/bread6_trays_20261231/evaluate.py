"""Score only reserved cases. Use the previous experiment's one-to-one spatial matching."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.with_name("yolo11n_bread14_spaced_20261231")
sys.path.insert(0, str(EXPERIMENT))
from train_spaced import ROOT, IDS, LIVE, START, SIDE, configure, digest, read, save
from evaluate_spaced import localization


def measure(row, items):
    # Adjacent cropped goods at the left and right of the melonpan have no SKU labels.
    partial = row["id"] == "177796583"
    ignore = [[0, 72, 125, 195], [400, 110, 500, 248]] if partial else []
    truth = [{"box": b} for b in row["boxes"]]
    geo = localization(dict(truth=truth, boxes=[p["box"] for p in items], ignore=ignore))
    target = row["class_id"]
    visible = [p for i, p in enumerate(items) if i not in geo["ignored"]]
    counts = Counter(p["class_id"] for p in visible if not p["review"])
    matches = [items[i] for i in geo["matches"]]
    return dict(id=row["id"], product=row["product"], targets=len(truth), raw=len(items),
                located=len(matches), correct=sum(p["class_id"] == target and not p["review"] for p in matches),
                first_choice=sum(p["class_id"] == target for p in matches),
                review=sum(p["review"] for p in visible), ignored=geo["ignored"],
                accepted=[i for i in geo["matches"] if items[i]["class_id"] == target and not items[i]["review"]],
                unmatched=len(geo["false_positive"]), merged=len(geo["merged"]),
                exact_counts=None if partial else counts == {target:len(truth)},
                target_count=counts[target], items=items)


def summarize(rows):
    fields = ("targets", "raw", "located", "correct", "first_choice", "review", "unmatched", "merged")
    return dict(**{k:sum(r[k] for r in rows) for k in fields},
                exact_counts=sum(r["exact_counts"] is True for r in rows),
                full=sum(r["exact_counts"] is not None for r in rows))


def main():
    data = read(HERE / "dataset/manifest.json")
    cases = [r for r in data["records"] if r["split"] in ("test", "challenge")]
    yolo = configure(HERE)
    previous = read(EXPERIMENT / "run_01/evaluation.json")
    paths = {"webcam": LIVE, "previous": START, "spaced": EXPERIMENT / "run_01/fit/weights/best.pt"}
    names = [p["name"] for p in data["mapping"]]
    assert IDS == [int(p["catalog_class_id"]) for p in data["mapping"]]
    result = {}
    for name in [*paths, "photo"]:
        if name in paths:
            assert digest(paths[name]) == previous[name]["sha256"]
            model = yolo(str(paths[name]))
            assert list(model.names.values()) == (names[:8] if name == "webcam" else names)
        groups = {"test": [], "challenge": []}
        for row in cases:
            source = ROOT / row["source"]
            assert hashlib.sha256(source.read_bytes()).hexdigest() == row["sha256"]
            if name == "photo":
                cached = read(HERE / "photo" / (row["id"] + ".json"))
                assert cached["sha256"] == row["sha256"]
                items = [dict(box=p["box"], class_id=p["class_id"], confidence=p["confidence"],
                              review=p["class_id"] is None or p["needs_review"]) for p in cached["detections"]]
            else:
                with Image.open(source) as im:
                    boxes = model.predict(im.convert("RGB"), device="cpu", imgsz=SIDE, conf=.001,
                                          iou=.45, max_det=100, verbose=False)[0].boxes
                items = [dict(box=r[:4], class_id=IDS[int(r[5])], confidence=r[4], review=False)
                         for r in boxes.data.tolist() if r[4] >= .25]
            groups[row["split"]].append(measure(row, items))
        result[name] = dict(rows=groups, summary={k:summarize(v) for k, v in groups.items()})
        print(name, result[name]["summary"], flush=True)
    save(HERE / "metrics.json", result)


if __name__ == "__main__":
    main()
