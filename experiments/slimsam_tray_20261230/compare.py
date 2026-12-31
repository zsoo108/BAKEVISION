"""Evaluate a fixed containment rule on saved masks and on the original boxes."""
import argparse
import base64
import json
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.yolo26_real_comparison.compare_real import area, inter, metrics, sha

CONTAINMENT = .90


def suppress_parts(rows, masks=None):
    """Retain larger instances. Do not use reference labels or class predictions."""
    def size(p):
        return area(p["box"]) if masks is None else p["area"]

    kept, removed = [], []
    for p in sorted(rows, key=lambda row: (-size(row), row["query"])):
        if size(p) <= 0:
            raise ValueError("빈 후보")
        q = p["query"]
        for other in kept:
            if masks is None:
                overlap = inter(p["box"], other["box"])
            else:
                overlap = np.count_nonzero(masks[q] & masks[other["query"]])
            ratio = float(overlap / size(p))
            if ratio >= CONTAINMENT:
                removed.append(dict(part=q, whole=other["query"], fraction=ratio))
                break
        else:
            kept.append(p)
    return kept, removed


def load_run(folder):
    sample = json.loads((HERE.parent / "dino_luna_20261230/sample.json").read_text("utf8"))
    report = json.loads((folder / "results.json").read_text("utf8"))
    if sample["image_sha256"] != report["image_sha256"]:
        raise ValueError("사진 불일치")
    masks = {}
    for p in report["selected"]:
        path = folder / p["mask_file"]
        if sha(path) != p["mask_sha256"] or p["query"] in masks:
            raise ValueError("마스크 해시 또는 후보 번호 오류")
        with Image.open(path) as im:
            if list(im.size) != sample["size"] or list(im.getbbox() or ()) != p["box"]:
                raise ValueError("마스크 해상도 또는 박스 불일치")
            mask = np.array(im, dtype=bool)
        if int(mask.sum()) != p["area"]:
            raise ValueError("마스크 면적 불일치")
        masks[p["query"]] = mask
    return sample, report, masks


def score(rows, sample):
    m = metrics(rows, sample["truth"], sample["ignored"])
    count = m["product_count"]["croissant"]
    return dict(queries=[p["query"] for p in rows], raw=count["raw"], scoped=count["scoped"],
                position=m["location_matches"], correct=m["class_correct"],
                fp=len(rows)-len(m["ignored_overlap_indices"])-m["class_correct"],
                ignored=[rows[i]["query"] for i in m["ignored_overlap_indices"]])


def compare(sample, report, masks):
    base = report["prompts"]
    selected = {p["query"]: p for p in report["selected"]}
    segmented = [selected[q] for q in report["kept_queries"]]
    output = dict(threshold=CONTAINMENT, dino=score(base, sample), sam=score(segmented, sample))
    for method, rows, use_masks in [("boxes_only", base, None), ("mask_parts", segmented, masks)]:
        start = perf_counter()
        kept, dropped = suppress_parts(rows, use_masks)
        ms = (perf_counter()-start)*1000
        output[method] = dict(**score(kept, sample), removed=dropped, postprocess_ms=ms)
    output["mask_overlaps"] = []
    for a, b in combinations(segmented, 2):
        i, j = a["query"], b["query"]
        intersection = np.count_nonzero(masks[i] & masks[j])
        if intersection:
            output["mask_overlaps"].append(dict(queries=[i,j],
                iou=intersection/(a["area"]+b["area"]-intersection),
                smaller_fraction=intersection/min(a["area"],b["area"])))
    return output


def render(folder, sample, report, result):
    photo = HERE.parent / "bplusplus_public_eval/originals/27111a7799d70394.jpg"
    if sha(photo) != sample["image_sha256"]:
        raise ValueError("원본 사진 불일치")

    def encoded(path):
        return base64.b64encode(path.read_bytes()).decode("ascii")

    masks = {p["query"]: encoded(folder / p["mask_file"]) for p in report["selected"]}
    data = dict(scores=result, masks=masks, truth=sample["truth"], size=sample["size"],
                prompts=report["prompts"], selected=report["selected"])
    template = (HERE / "view.html").read_text(encoding="utf8")
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    with (folder / "comparison.html").open("x", encoding="utf8") as f:
        f.write(template.replace("__PHOTO__", encoded(photo)).replace("__DATA__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--html", action="store_true")
    args = parser.parse_args()
    sample, report, masks = load_run(args.folder)
    result = compare(sample, report, masks)
    if args.html:
        render(args.folder, sample, report, result)
    if args.save:
        with (args.folder/"comparison.json").open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    for key, value in result.items():
        if key != "mask_overlaps":
            print(key, value)
