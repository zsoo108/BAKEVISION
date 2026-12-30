"""Package completed BAKEVISION A/B runs without modifying their source files."""

import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ARMS = ("rtdetr_real_only", "rtdetr_real_synthetic")


def package_results(results):
    results = Path(results).resolve(strict=True)
    archive = results.parent / "BAKEVISION_RTDETR_AB_RESULTS.zip"
    if archive.exists():
        raise FileExistsError(f"기존 ZIP을 먼저 다른 위치에 보관하세요: {archive}")

    files, missing, evaluation_missing = [], [], []
    for name in ARMS:
        arm = results / name
        for filename in ("best.json", "epoch_log.json", "settings.json"):
            path = arm / filename
            (files if path.is_file() else missing).append(path)

        best = arm / "best.json"
        if best.is_file():
            directory = json.loads(best.read_text(encoding="utf-8"))["directory"]
            if not re.fullmatch(r"best_epoch_\d+", directory):
                raise ValueError(f"잘못된 최적 체크포인트 경로: {best}")
            checkpoint = arm / directory
            for filename in ("model.safetensors", "config.json", "preprocessor_config.json"):
                path = checkpoint / filename
                if not path.is_file():
                    missing.append(path)
            files.extend(path for path in checkpoint.rglob("*") if path.is_file())

        for split in ("valid", "dev_trays"):
            evaluations = []
            overlays = []
            for device in ("cuda", "cpu"):
                folder = arm / f"{split}_{device}"
                evaluation = folder / "evaluation.json"
                if evaluation.is_file():
                    evaluations.append(evaluation)
                if split == "dev_trays":
                    overlays.extend(sorted(folder.glob("prediction_*.jpg")))
            if not evaluations:
                evaluation_missing.append(f"{name}/{split}_{{cuda,cpu}}/evaluation.json")
            if split == "dev_trays" and not overlays:
                evaluation_missing.append(f"{name}/dev_trays_{{cuda,cpu}}/prediction_*.jpg")
            files.extend(evaluations + overlays)

    for path in missing:
        print(f"필수 파일 누락: {path.relative_to(results)}")
    for path in evaluation_missing:
        print(f"평가 산출물 누락: {path}")
    if missing:
        raise FileNotFoundError("학습 산출물이 부족해 ZIP을 생성하지 않았습니다.")

    entries = sorted(set(files))
    for path in entries:
        if not path.resolve().is_relative_to(results):
            raise ValueError(f"결과 폴더 밖을 가리키는 파일: {path}")
    with ZipFile(archive, mode="x", compression=ZIP_DEFLATED, compresslevel=1) as zip_file:
        for path in entries:
            zip_file.write(path, path.relative_to(results).as_posix())
    with ZipFile(archive) as zip_file:
        if len(zip_file.infolist()) != len(entries) or zip_file.testzip() is not None:
            raise RuntimeError(f"ZIP 무결성 검증 실패: {archive}")
    print(f"저장 위치: {archive}")
    print(f"파일 수: {len(entries)} · 크기: {archive.stat().st_size:,} 바이트")
    return archive


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="rtdetr_ab_results 또는 배치별 결과 폴더")
    package_results(parser.parse_args().results)
