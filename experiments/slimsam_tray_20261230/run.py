"""One frozen photo, relaxed DINO prompts, SlimSAM and masked CLIP. CPU only."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.dino_clip import LocalRunner, TRIAL_CONFIG, photo_clip_configuration
from experiments.dino_sam_croissant_20261125 import run_experiment as sam

CHECKPOINT = sam.HERE / "checkpoints/slimsam-50-uniform"
SAM_SHA = "c6146291d993f315ae1951e1209555d6c9dea1404546dc54edbc3f15fb1d8e69"
SAMPLE = HERE.parent / "dino_luna_20261230/sample.json"


def source():
    manifest = sam.EVAL / "evaluation_manifest.json"
    if sam.sha(manifest) != sam.MANIFEST_SHA:
        raise ValueError("평가 자료가 변경됐습니다.")
    photo, = sam.read(manifest)["samples"]
    path = sam.EVAL / photo["path"]
    if sam.sha(path) != photo["sha256"] or photo["image_id"] != "27111a7799d70394":
        raise ValueError("원본 이미지가 다릅니다.")
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if list(image.size) != photo["size"]:
        raise ValueError("원본 해상도를 확인하세요.")
    return photo, image


def check_prompts(candidates, digest):
    saved = sam.read(SAMPLE)
    variant = saved["dino"]["완화"]
    if saved["image_sha256"] != digest or any(TRIAL_CONFIG[k] != v for k, v in variant["settings"].items()):
        raise ValueError("이전 비교와 사진 또는 DINO 설정이 다릅니다.")
    for p, old in zip(candidates, variant["rows"], strict=True):
        if not np.allclose(p["box"], old["box"], atol=.01, rtol=0) or p["class_id"] != old["class_id"]:
            raise ValueError("이전 DINO+CLIP 완화 결과와 다릅니다.")
        p["query"] = old["query"]


def main(out):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers

    torch.set_num_threads(4)
    photo, image = source()
    if sam.sha(CHECKPOINT / "model.safetensors") != SAM_SHA:
        raise ValueError("SlimSAM 가중치가 다릅니다.")
    out.mkdir(parents=True, exist_ok=False)
    prompts, ids = photo_clip_configuration()
    start = perf_counter()
    runner = LocalRunner(ROOT / "models/dino-clip/dino", ROOT / "models/dino-clip/clip", clip_prompt_sets=prompts)
    load_ms = sam.elapsed(start)
    start = perf_counter()
    candidates = [sam.as_prediction(*p, ids) for p in runner(image, trial=True)]
    dino_ms = sam.elapsed(start)
    check_prompts(candidates, photo["sha256"])

    selected, total, sam_ms, sam_load_ms = sam.sam_segment(image, candidates, CHECKPOINT, torch)
    start = perf_counter()
    sam.classify(runner, image, selected, candidates, ids)
    kept = sam.suppress(selected)
    post_ms = sam.elapsed(start)
    for p in selected:
        p["query"] = candidates[p["prompt_id"] - 1]["query"]
        mask = Image.fromarray(p.pop("mask"))
        name = f"q{p['query']}.png"
        mask.save(out / name)
        p["mask_file"] = name
        p["mask_sha256"] = sam.sha(out / name)

    report = dict(image_sha256=photo["sha256"], manifest_sha256=sam.MANIFEST_SHA,
                  sam_sha256=SAM_SHA, torch=torch.__version__, transformers=transformers.__version__,
                  threads=torch.get_num_threads(), sam_settings=sam.CONFIG,
                  dino_settings=sam.read(SAMPLE)["dino"]["완화"]["settings"], stages=runner.stage_counts,
                  ms=dict(dino_clip_load=load_ms, sam_load=sam_load_ms, dino_clip=dino_ms,
                          sam=sam_ms, masked_clip_nms=post_ms, pipeline=dino_ms+sam_ms+post_ms),
                  raw_masks=total, selected=selected, kept_queries=[p["query"] for p in kept],
                  prompts=candidates, baseline=sam.summarize(candidates, photo),
                  segmented=sam.summarize(kept, photo))
    sam.write(out / "results.json", report)
    print(json.dumps({k: report[k] for k in ("stages","ms","raw_masks","kept_queries","baseline","segmented")}))
    for p in selected:
        print(p["query"], p["box"], p["label"], p["area"], round(p["sam_score"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output)
