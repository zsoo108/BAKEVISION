
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import imagehash
import yaml

DATA_DIR = Path("data/bread")
SPLITS = ["train", "valid", "test"]

# 1. 클래스 정보 불러오기
with open(DATA_DIR / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]

records = []

# 2. 이미지와 라벨 수집
for split in SPLITS:
    image_dir = DATA_DIR / split / "images"
    label_dir = DATA_DIR / split / "labels"

    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        label_path = label_dir / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            continue

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if len(lines) != 1:
            print("확인 필요:", image_path)
            continue

        class_id = int(lines[0].split()[0])

        with Image.open(image_path) as img:
            phash = imagehash.phash(
                img.convert("RGB")
            )

        records.append({
            "path": image_path,
            "split": split,
            "class_id": class_id,
            "phash": phash
        })

print("전체 이미지:", len(records))

# 3. Union-Find로 유사 이미지 그룹화
parent = list(range(len(records)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra

# 같은 클래스에서 pHash 거리 4 이하를 후보로 묶음
for i in range(len(records)):
    for j in range(i + 1, len(records)):
        a = records[i]
        b = records[j]

        if a["class_id"] != b["class_id"]:
            continue

        distance = a["phash"] - b["phash"]

        if distance <= 4:
            union(i, j)

# 4. 그룹 결과 정리
groups = defaultdict(list)

for i, record in enumerate(records):
    groups[find(i)].append(record)

print("\n===== 전체 그룹 검사 =====")
print("전체 그룹 수:", len(groups))

cross_split_groups = []

for group in groups.values():
    splits = {item["split"] for item in group}

    if len(splits) > 1:
        cross_split_groups.append(group)

print(
    "분할 간 걸쳐 있는 그룹:",
    len(cross_split_groups)
)

# 5. 클래스별 그룹 확인
print("\n===== 클래스별 그룹 현황 =====")

for class_id, name in enumerate(names):
    class_groups = [
        group for group in groups.values()
        if group[0]["class_id"] == class_id
    ]

    total_images = sum(
        len(group) for group in class_groups
    )

    largest = max(
        (len(group) for group in class_groups),
        default=0
    )

    print(f"\n{name}")
    print("이미지 수:", total_images)
    print("그룹 수:", len(class_groups))
    print("최대 그룹 크기:", largest)

# 6. 그룹 크기 분석
sizes = Counter(
    len(group) for group in groups.values()
)

print("\n===== 그룹 크기 분포 =====")

for size, count in sorted(sizes.items()):
    print(f"{size}장 그룹: {count}개")

print("\n검사 완료!")
print("원본 데이터는 변경하지 않았습니다.")
