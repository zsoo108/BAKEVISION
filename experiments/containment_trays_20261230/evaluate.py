"""Replay the fixed 90% rule. No inference, network requests or checkout."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
sys.path.insert(0, str(ROOT))
from backend.catalog import ACTIVE_CLASSES
from experiments.slimsam_tray_20261230.compare import CONTAINMENT, suppress_parts
from experiments.yolo26_real_comparison.compare_real import area, inter, iou, sha
from experiments.containment_trays_20261230.infer import read, sources


def references():
    old = read(EXP / "clip_cpu_bread20_20261130/tray_detections.json")
    # Only the salt breads were annotated in this mixed photo.
    refs = {r["id"]: dict(truth=r["truth"], ignored=r["ignore"], sha256=r["sha256"],
                          scope="target" if r["id"] == "tray_01bbcbd7d07643b8" else "full")
            for r in old if r["id"].startswith("tray_")}
    intake = ROOT / "data/bread20_intake_20261130"
    digest = {r["id"]: r["sha256"] for r in read(intake / "intake_manifest.json")}
    for path in (EXP / "clip_cpu_bread14_round3_20261130/validation_boxes.json",
                 intake / "holdout_annotations.json"):
        for key, r in read(path).items():
            if r["class_id"] in ACTIVE_CLASSES:
                refs[key] = dict(truth=[dict(class_id=r["class_id"], box=b) for b in r["boxes_xyxy"]],
                                 ignored=r["ignore_xyxy"], sha256=digest[key],
                                 scope="target" if r["scope"] == "target_only" else "full")
    return refs


def score(rows, ref):
    # The same geometric matching as clip_cpu_bread20_20261130/tray_compare.py,
    # using stable detector indices even when suppression changes the row order.
    truth = ref["truth"]
    gt = [g["box"] for g in truth]
    scope = ACTIVE_CLASSES if ref["scope"] != "target" else {g["class_id"] for g in truth}
    boxes = {p["query"]: p["box"] for p in rows}
    labels = {p["query"]: p["class_id"] for p in rows}
    merged = {q for q, b in boxes.items() if sum(inter(b,t) >= .5*area(t) for t in gt) >= 2}
    pairs = [(iou(b,t), q, j) for q,b in boxes.items() if q not in merged for j,t in enumerate(gt)]
    matches = {}
    for overlap, q, j in sorted(pairs, reverse=True):
        if overlap < .5:
            break
        if q not in matches and j not in matches.values():
            matches[q] = j
    ignored = {q for q,b in boxes.items() if q not in matches and q not in merged
               and any(inter(b,t) >= .5*area(b) for t in ref["ignored"])}
    hits = {q:j for q,j in matches.items() if labels[q] in scope and labels[q] == truth[j]["class_id"]}
    expected = Counter(g["class_id"] for g in truth if g["class_id"] in scope)
    counts = Counter(k for q,k in labels.items() if q not in ignored and k in scope)
    return dict(candidates=len(rows), location=len(matches), correct=len(hits), fp=counts.total()-len(hits),
                missed=expected.total()-len(hits), quantity_error=sum(abs(counts[k]-expected[k]) for k in scope),
                counts=counts, expected=expected, matches=matches, hits=hits, merged=sorted(merged),
                ignored=sorted(ignored))


def review_groups(rows, removed):
    """Restore all boxes when one parent would remove multiple children."""
    counts = Counter(r["whole"] for r in removed)
    groups = {q: [r["part"] for r in removed if r["whole"] == q]
              for q,n in counts.items() if n >= 2}
    dropped = {r["part"] for r in removed if r["whole"] not in groups}
    return [p for p in rows if p["query"] not in dropped], groups


def assess(key, rows, ref):
    kept, removed = suppress_parts(rows)
    guarded, groups = review_groups(rows, removed)
    before, after, review = score(rows, ref), score(kept, ref), score(guarded, ref)
    def lost(field, stage):
        return sorted(set(before[field].values()) - set(stage[field].values()))
    return dict(id=key, scope=ref["scope"], truth=len(ref["truth"]), active=before["expected"].total(),
                before=before, after=after, guarded=review, groups=groups, removed=removed,
                lost_positions=lost("matches", after), lost_correct=lost("hits", after),
                guarded_lost_positions=lost("matches", review), guarded_lost_correct=lost("hits", review))


def replay(folder):
    refs = references()
    photos = sources()
    settings = read(folder / "settings.json")["settings"]
    if settings != read(EXP/"dino_luna_20261230/sample.json")["dino"]["완화"]["settings"] or CONTAINMENT != .90:
        raise ValueError("Fixed comparison settings changed")
    outcomes = []
    for key, item in photos.items():
        data = read(folder / f"{key}.json")
        ref = refs[key] if not key.startswith("empty_") else dict(
            truth=[], ignored=[], sha256=item["sha256"], scope="synthetic_empty")
        if data["id"] != key or not data["sha256"] == ref["sha256"] == item["sha256"]:
            raise ValueError(f"Input changed: {key}")
        w,h = data["size"]
        for p in data["rows"] + ref["truth"]:
            x,y,r,b = p["box"]
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError(f"Invalid box: {key}")
        outcomes.append(assess(key, data["rows"], ref))
    return outcomes


def summarize(outcomes):
    results = {}
    for group in ("full", "target", "synthetic_empty"):
        items = [r for r in outcomes if r["scope"] == group]
        totals = dict(photos=len(items), objects=sum(r["truth"] for r in items), active=sum(r["active"] for r in items),
                      removed=sum(len(r["removed"]) for r in items),
                      lost_positions=sum(len(r["lost_positions"]) for r in items),
                      lost_correct=sum(len(r["lost_correct"]) for r in items))
        totals.update(review_groups=sum(len(r["groups"]) for r in items),
                      guarded_lost_positions=sum(len(r["guarded_lost_positions"]) for r in items),
                      guarded_lost_correct=sum(len(r["guarded_lost_correct"]) for r in items))
        for stage in ("before", "after", "guarded"):
            totals[stage] = {k:sum(r[stage][k] for r in items) for k in
                             ("candidates","location","correct","fp","missed","quantity_error")}
        results[group] = totals
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    results = replay(args.folder)
    summary = summarize(results)
    for r in results:
        print(r["id"], r["scope"], r["active"], r["removed"], r["lost_positions"], r["lost_correct"],
              [(r[s]["candidates"],r[s]["location"],r[s]["correct"],r[s]["fp"],r[s]["quantity_error"])
               for s in ("before","after","guarded")])
    print(json.dumps(summary, indent=2))
    if args.save:
        with (args.folder/"evaluation.json").open("x", encoding="utf8") as f:
            json.dump(dict(threshold=CONTAINMENT, summary=summary, results=results), f, indent=2, allow_nan=False)
