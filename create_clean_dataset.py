
from pathlib import Path
from collections import defaultdict, Counter
from shutil import copy2
import random
import yaml

# 기존 prepare_dataset.py를 실행해
# records, groups, names 정보를 가져옴
import runpy

data = runpy.run_path("prepare_dataset.py")

records = data["records"]
groups = data["groups"]
names = data["names"]

SOURCE_DIR = Path("data/bread")
TARGET_DIR = Path("data/bread_clean")

SEED = 42
random.seed(SEED)

# 기존 데이터 보호
if TARGET_DIR.exists():
    raise FileExistsError(
        f"{TARGET_DIR} 폴더가 이미 있습니다. "
        "기존 결과를 확인한 뒤 진행하세요."
    )

# 클래스별 그룹 정리
class_groups = defaultdict(list)

for group in groups.values():
    class_id = group[0]["class_id"]
    class_groups[class_id].append(group)

split_records = {
    "train": [],
    "valid": [],
    "test": []
}

# 클래스별 그룹 분할
for class_id, group_list in class_groups.items():
    random.shuffle(group_list)

    n = len(group_list)

    n_train = int(n * 0.7)
    n_valid = int(n * 0.2)

    train_groups = group_list[:n_train]
    valid_groups = group_list[n_train:n_train + n_valid]
    test_groups = group_list[n_train + n_valid:]

    for split, selected in [
        ("train", train_groups),
        ("valid", valid_groups),
        ("test", test_groups)
    ]:
        for group in selected:
            split_records[split].extend(group)

# 새 폴더에 복사
for split, items in split_records.items():
    image_dir = TARGET_DIR / split / "images"
    label_dir = TARGET_DIR / split / "labels"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for record in items:
        source_image = record["path"]
        original_split = record["split"]

        source_label = (
            SOURCE_DIR
            / original_split
            / "labels"
            / f"{source_image.stem}.txt"
        )

        # 파일명 충돌 방지
        new_name = (
            f"{original_split}_{source_image.stem}"
        )

        copy2(
            source_image,
            image_dir / f"{new_name}{source_image.suffix}"
        )

        copy2(
            source_label,
            label_dir / f"{new_name}.txt"
        )

# YOLO 설정 파일 생성
config = {
    "path": TARGET_DIR.resolve().as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(names),
    "names": names
}

with open(
    TARGET_DIR / "data.yaml",
    "w",
    encoding="utf-8"
) as f:
    yaml.safe_dump(
        config,
        f,
        allow_unicode=True,
        sort_keys=False
    )

# 결과 확인
print("\n===== 새로운 데이터셋 =====")

total = 0

for split, items in split_records.items():
    counts = Counter(
        item["class_id"] for item in items
    )

    print(f"\n[{split.upper()}]")
    print("이미지 수:", len(items))

    for class_id, name in enumerate(names):
        print(f"{name}: {counts[class_id]}")

    total += len(items)

print("\n전체 이미지 수:", total)
print("저장 경로:", TARGET_DIR)
print("원본 데이터는 변경하지 않았습니다.")