"""Compare the production, previous and new detectors at a common operating point."""
import argparse
import csv
import sys
from collections import Counter

from PIL import Image, ImageOps

from train_spaced import (HERE, IDS, LIVE, NEW, ROOT, SIDE, START, configure,
                          digest, load_source, read, save)

sys.path.insert(0, str(HERE.with_name("clip_cpu_bread14_round3_20261130")))
from common import test_scenes
from tray_compare import localization

PHOTO = "tray_eb4a027260e0462c"


def cases(dest, manifest):
    seen = {s["sha256"] for s in manifest["sources"] if s["split"] != "test"}
    for scene in test_scenes():
        assert scene["sha256"] not in seen and digest(ROOT / scene["path"]) == scene["sha256"]
        with Image.open(ROOT / scene["path"]) as im:
            yield "real_tray", scene, ImageOps.exif_transpose(im).convert("RGB")
    for row in manifest["sources"]:
        if row["split"] == "test":
            assert row["sha256"] not in seen and digest(ROOT / row["path"]) == row["image_sha256"]
            image, box = load_source(row)
            yield "single", dict(id=row["path"], ignore=[], scope="single_object",
                                 truth=[dict(class_id=row["class_id"], box=box)]), image
    # Solid empty backgrounds repeat across splits. Only evaluate populated trays.
    earlier = {r["sha256"] for r in manifest["samples"] if r["split"] != "test"}
    for row in manifest["samples"]:
        if row["split"] == "test" and row["boxes"]:
            assert row["sha256"] not in earlier
            assert digest(dest / row["path"]) == row["sha256"]
            with Image.open(dest / row["path"]) as im:
                yield "synthetic", dict(id=row["path"], ignore=[], scope="full_visible_tray",
                    truth=[dict(class_id=c, box=b) for c, b in row["boxes"]]), im.convert("RGB")


def score(scene, predictions):
    geo = localization(dict(scene, boxes=[p["box"] for p in predictions]))
    truth = scene["truth"]
    expected = Counter(t["class_id"] for t in truth if t["class_id"] in IDS)
    actual = Counter(p["class_id"] for i, p in enumerate(predictions) if i not in geo["ignored"])
    located = Counter(truth[j]["class_id"] for j in geo["matches"].values() if truth[j]["class_id"] in IDS)
    correct = Counter(truth[j]["class_id"] for i, j in geo["matches"].items()
                      if truth[j]["class_id"] == predictions[i]["class_id"])
    return dict(id=scene["id"], scope=scene["scope"], expected=expected, predicted=actual,
                located=located, correct=correct, merges=len(geo["merged"]),
                unmatched=len(geo["false_positive"]), detections=predictions)


def summarize(rows):
    totals = {k:sum((row[k] for row in rows), Counter()) for k in ("expected", "predicted", "located", "correct")}
    full = [r for r in rows if r["scope"] == "full_visible_tray"]
    return dict(images=len(rows), totals={k:sum(v.values()) for k, v in totals.items()},
                added_six={k:sum(v[c] for c in NEW) for k, v in totals.items()},
                by_class={c:{k:v[c] for k, v in totals.items()} for c in IDS},
                merged=sum(row["merges"] for row in rows),
                unmatched=sum(row["unmatched"] for row in rows),
                full_images=len(full), exact_counts=sum(r["expected"] == r["predicted"] for r in full))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=int, default=1)
    args = cli.parse_args()
    dest = HERE / f"run_{args.run:02}"
    manifest = read(dest / "manifest.json")
    assert digest(START) == manifest["start"] and digest(LIVE) == manifest["live"]
    with (dest / "fit/results.csv").open(encoding="utf8") as f:
        assert [int(row["epoch"]) for row in csv.DictReader(f)] == list(range(1, 6))
    YOLO = configure(dest)
    output = {}
    for tag, path in [("webcam", LIVE), ("previous", START), ("spaced", dest / "fit/weights/best.pt")]:
        assert path.is_file()
        model = YOLO(str(path))
        names = [p["name"] for p in manifest["mapping"]]
        assert list(model.names.values()) == (names[:8] if tag == "webcam" else names)
        groups = {"real_tray": [], "single": [], "synthetic": []}
        for group, scene, image in cases(dest, manifest):
            result = model.predict(image, device="cpu", imgsz=SIDE, conf=.001, iou=.45,
                                   max_det=100, verbose=False)[0]
            items = [dict(box=b[:4], confidence=b[4], class_id=IDS[int(b[5])])
                     for b in result.boxes.data.cpu().tolist() if b[4] >= .25]
            groups[group].append(score(scene, items))
        metrics = {k:summarize(v) for k, v in groups.items()}
        assert metrics["real_tray"]["totals"]["expected"] == 53
        assert metrics["synthetic"]["images"] == 34
        photo = next(x for x in groups["real_tray"] if x["id"] == PHOTO)
        assert photo["expected"] == {1:3, 8:6}
        output[tag] = dict(weights=path.relative_to(ROOT).as_posix(), sha256=digest(path),
                           metrics=metrics, photo=photo, results=groups)
        for group, data in metrics.items():
            print(tag, group, data["totals"], "six:", data["added_six"], "merged:", data["merged"],
                  "exact:", data["exact_counts"], "/", data["full_images"], flush=True)
        print(tag, "nine breads:", photo["predicted"], "correct:", photo["correct"], flush=True)
    assert digest(START) == manifest["start"] and digest(LIVE) == manifest["live"]
    save(dest / "evaluation.json", output)


if __name__ == "__main__":
    main()
