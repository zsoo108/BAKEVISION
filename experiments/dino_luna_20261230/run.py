"""Offline DINO+CLIP / Luna review experiment. Never calls a model or the POS."""
import argparse
import base64
from collections import Counter
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from backend.catalog import ACTIVE_CLASSES
from experiments.yolo26_real_comparison.compare_real import EVAL, MANIFEST_SHA, iou, metrics, sha

MODES = {"기본": "baseline", "완화": "confidence_015_area_030_nms_055"}
PHOTO = EVAL / "originals/27111a7799d70394.jpg"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extract():
    """Export only the frozen evidence needed for replay, with no local paths."""
    manifest = EVAL / "evaluation_manifest.json"
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError("평가 자료가 달라졌습니다.")
    sample, = read(manifest)["samples"]
    audit = read(HERE.parent / "dino_clip_stage_audit_20261126/full_results/results.json")
    luna = read(HERE.parent / "openai_tray_20261230/gpt-6-luna.json")
    if not (sha(PHOTO) == sample["sha256"] == audit["image_sha256"] == luna["image_sha256"]
            and audit["truth"] == sample["objects"] and luna["model"] == "gpt-6-luna"):
        raise ValueError("사진, 정답 또는 모델이 다릅니다.")
    with (ROOT / "products.csv").open(encoding="utf-8-sig") as f:
        names = {int(r["class_id"]): r["name"] for r in csv.DictReader(line for line in f if line.strip())}
    labels = read(ROOT / "data/bread20_preparation/classes.json")["classes"]
    ids = {r["name"].replace("_", ""): r["class_id"] for r in labels}
    variants = {}
    for mode, key in MODES.items():
        variant = audit["variants"][key]
        rows = []
        for p in variant["predictions"]:
            if ids[p["label"]] != p["class_id"]:
                raise ValueError("DINO 품목 매핑 오류")
            rows.append({k: p[k] for k in ("query", "box", "class_id", "score", "clip_margin")})
        variants[mode] = dict(settings=variant["settings"], rows=rows)
    external = []
    for p in luna["rows"]:
        if names.get(p["class_id"], "미확인") != p["name"]:
            raise ValueError("Luna 품목 매핑 오류")
        external.append(dict(box=p["box"], class_id=p["class_id"]))
    used = {row["class_id"] for group in [external] + [v["rows"] for v in variants.values()] for row in group}
    return dict(image_sha256=sample["sha256"], size=sample["size"], source=sample["original_landing_url"],
                license=sample["license"], author=sample["author"],
                names={str(k): names[k] for k in sorted(used & ACTIVE_CLASSES)},
                dino=variants, luna=external, truth=sample["objects"], ignored=sample["ignore_objects"])


def compare(dino, luna, trial=False):
    """No labels from the reference photo. Preserve ambiguous matches for staff."""
    if dino is None or luna is None:
        raise ValueError("모델 결과가 누락되었습니다.")
    left = [[] for _ in dino]
    right = [[] for _ in luna]
    for i, a in enumerate(dino):
        for j, b in enumerate(luna):
            overlap = iou(a["box"], b["box"])
            if overlap >= .5:
                left[i].append((j, overlap))
                right[j].append((i, overlap))

    def reasons(row, matches, opposite, others):
        flags = []
        if row["class_id"] not in ACTIVE_CLASSES:
            flags.append("미확인")
        if not matches:
            flags.append("상대 박스 없음")
        elif len(matches) > 1 or len(opposite[matches[0][0]]) > 1:
            flags.append("여러 후보 겹침")
        elif row["class_id"] != others[matches[0][0]]["class_id"]:
            flags.append("품목 불일치")
        return flags

    d_flags = [reasons(p, left[i], right, luna) for i, p in enumerate(dino)]
    l_flags = [reasons(p, right[j], left, dino) for j, p in enumerate(luna)]
    for i, row in enumerate(dino):
        if (row["score"] < .20 if trial else row["clip_margin"] < .05):
            d_flags[i].append("기존 검토 대상")
            for j, _ in left[i]:
                l_flags[j].append("기존 검토 대상")
    counts = [Counter(p["class_id"] for p in rows) for rows in (dino, luna)]
    different = counts[0] != counts[1]
    return dict(counts=counts, count_mismatch=different, links=left, d_flags=d_flags, l_flags=l_flags,
                review=bool(different or any(d_flags) or any(l_flags) or not dino))


def evaluate(sample):
    """Score only after deciding which raw boxes warrant review."""
    def score(rows):
        m = metrics(rows, sample["truth"], sample["ignored"])
        fp = len(rows) - len(m["ignored_overlap_indices"]) - m["class_correct"]
        return dict(correct=m["class_correct"], fp=fp, ignored=m["ignored_overlap_indices"],
                    croissant=m["product_count"]["croissant"])

    results = {}
    for mode, variant in sample["dino"].items():
        dino = variant["rows"]
        result = compare(dino, sample["luna"], trial=mode == "완화")
        unflagged = [row for row, flags in zip(dino, result["d_flags"], strict=True) if not flags]
        result.update(dino=score(dino), luna=score(sample["luna"]), unflagged=score(unflagged))
        results[mode] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-sources", action="store_true", help="로컬 원본 대조")
    parser.add_argument("--html", type=Path, help="새 오프라인 HTML 저장 경로")
    args = parser.parse_args()
    sample = read(HERE / "sample.json")
    if args.verify_sources and sample != extract():
        sys.exit("저장된 입력이 원본과 다릅니다.")
    results = evaluate(sample)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.html:
        if args.html.suffix.lower() != ".html" or sha(PHOTO) != sample["image_sha256"]:
            sys.exit("HTML 경로 또는 사진 해시를 확인하세요.")
        payload = json.dumps([sample, results], ensure_ascii=False).replace("<", "\\u003c")
        html = (HERE / "view.html").read_text(encoding="utf8")
        html = html.replace("__PHOTO__", base64.b64encode(PHOTO.read_bytes()).decode("ascii"))
        with args.html.open("x", encoding="utf8") as f:
            f.write(html.replace("__PAYLOAD__", payload))


if __name__ == "__main__":
    main()
