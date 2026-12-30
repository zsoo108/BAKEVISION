
from pathlib import Path
from collections import Counter
import yaml

# 데이터셋 경로
DATA_DIR = Path("data/bread")

# 클래스 정보 읽기
with open(DATA_DIR / "data.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

class_names = config["names"]

print("===== 클래스 정보 =====")
print("클래스 개수:", len(class_names))

for idx, name in enumerate(class_names):
    print(f"{idx}: {name}")

print("\n===== 데이터셋 검사 =====")

for split in ["train", "valid", "test"]:
    image_dir = DATA_DIR / split / "images"
    label_dir = DATA_DIR / split / "labels"

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    extra_labels = label_stems - image_stems

    counts = Counter()
    invalid_lines = 0

    for label_file in labels:
        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
                valid = (
                    0 <= class_id < len(class_names)
                    and all(0 <= v <= 1 for v in coords)
                )

                if valid:
                    counts[class_id] += 1
                else:
                    invalid_lines += 1

            except ValueError:
                invalid_lines += 1

    print(f"\n[{split.upper()}]")
    print("이미지 수:", len(images))
    print("라벨 파일 수:", len(labels))
    print("라벨 없는 이미지:", len(missing_labels))
    print("이미지 없는 라벨:", len(extra_labels))
    print("잘못된 라벨 줄:", invalid_lines)
    print("총 객체 수:", sum(counts.values()))

    for class_id, name in enumerate(class_names):
        print(f"  {name}: {counts[class_id]}개")