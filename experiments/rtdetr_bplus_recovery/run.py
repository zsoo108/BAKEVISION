"""Replay B+ candidates. Ground truth is passed only to metrics."""
import json
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "rtdetr_bplus_postprocess"
sys.path.insert(0, str(PREVIOUS))
from run import area, assess, coverage, intersection, iou, suppress


def recover(rows, min_votes, overlap):
    baseline = suppress([p for p in rows if p["score"] >= .25], False)
    removed, restored, decisions = set(), [], []
    for parent in baseline:
        if parent["score"] >= .65:
            continue
        inside = [
            p for p in rows if .03 <= p["score"] < .25
            and .10 <= area(p["box"]) / area(parent["box"]) <= .55
            and coverage(parent["box"], p["box"]) >= .85
            and not any(iou(p["box"], q["box"]) >= .45
                        for q in baseline if q is not parent)
        ]
        qualified = []
        for p in suppress(inside, False):
            votes = {q["query"] for q in inside if q["class"] == p["class"]
                     and iou(q["box"], p["box"]) >= overlap}
            if len(votes) >= min_votes:
                qualified.append((p, len(votes)))
        pairs = []
        for (a, va), (b, vb) in combinations(qualified, 2):
            union = area(a["box"]) + area(b["box"]) - intersection(a["box"], b["box"])
            if a["query"] != b["query"] and iou(a["box"], b["box"]) <= .20 and union >= .35 * area(parent["box"]):
                pairs.append((va + vb, a["score"] + b["score"], a, b))
        if not pairs:
            continue
        _, _, a, b = max(pairs, key=lambda item: item[:2])
        if any(iou(p["box"], q["box"]) >= .45 for p in (a, b) for q in restored):
            continue
        removed.add(parent["rank"])
        restored.extend((a, b))
        decisions.append(dict(parent=parent["rank"], children=[a["rank"], b["rank"]]))
    return [p for p in baseline if p["rank"] not in removed] + restored, decisions


def main():
    source = json.loads((PREVIOUS / "final_results.json").read_text(encoding="utf-8"))
    output = []
    for sample in source["results"]:
        rows = sample["raw640"]["valid_rows"]
        base = [p for p in rows if p["score"] >= .25]
        variants = {"baseline": (base, []), "nms": (suppress(base, False), [])}
        for name, votes, overlap in (("strict", 2, .65), ("relaxed", 2, .5), ("geometry", 1, .65)):
            variants[name] = recover(rows, votes, overlap)
        truth = sample["truth"]
        results = {}
        for name, (predictions, decisions) in variants.items():
            metric = assess(predictions, truth)
            matched = {m["rank"] for m in metric["matches"]}
            orphan = [p["rank"] for p in predictions if p["rank"] not in matched
                      and max(coverage(p["box"], g["box"]) for g in truth) < .5]
            results[name] = dict(metrics=metric, predictions=predictions, replacements=decisions,
                                 unmatched_low_coverage=orphan,
                                 review_only_ranks=[r for d in decisions for r in d["children"]])
        output.append(dict(image=sample["image"], results=results))
    with (HERE / "results.json").open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
