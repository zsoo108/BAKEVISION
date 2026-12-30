
from pathlib import Path
from collections import defaultdict
from PIL import Image
import hashlib
import imagehash

DATA_DIR = Path("data/bread")
SPLITS = ["train", "valid", "test"]

# 이미지 정보 저장
records = []

for split in SPLITS:
    image_dir = DATA_DIR / split / "images"

    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        with open(path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        with Image.open(path) as img:
            phash = imagehash.phash(img.convert("RGB"))

        records.append({
            "split": split,
            "path": str(path),
            "sha256": file_hash,
            "phash": phash
        })

print("===== 전체 이미지 =====")
print("검사 이미지 수:", len(records))

# 1. 완전 중복 검사
hash_groups = defaultdict(list)

for record in records:
    hash_groups[record["sha256"]].append(record)

exact_groups = [
    group for group in hash_groups.values()
    if len({r["split"] for r in group}) > 1
]

print("\n===== 데이터 분할 간 완전 중복 =====")
print("중복 그룹 수:", len(exact_groups))

for group in exact_groups[:10]:
    for item in group:
        print(item["split"], item["path"])
    print("---")

# 2. 유사 이미지 검사
print("\n===== 데이터 분할 간 유사 이미지 =====")

similar_pairs = []

for i in range(len(records)):
    for j in range(i + 1, len(records)):
        a = records[i]
        b = records[j]

        if a["split"] == b["split"]:
            continue

        distance = a["phash"] - b["phash"]

        if distance <= 5:
            similar_pairs.append((a, b, distance))

print("유사 이미지 쌍 수:", len(similar_pairs))

for a, b, distance in similar_pairs[:20]:
    print(
        f"[거리 {distance}]",
        a["split"], a["path"],
        "<->",
        b["split"], b["path"]
    )

print("\n검사 완료! 원본 파일은 변경하지 않았습니다.")


import matplotlib.pyplot as plt
from PIL import Image

# 유사도가 높은 순서로 정렬
similar_pairs.sort(key=lambda x: x[2])

# 상위 12쌍 선택
selected_pairs = similar_pairs[:12]

fig, axes = plt.subplots(
    len(selected_pairs), 2,
    figsize=(10, max(4, len(selected_pairs) * 3))
)

if len(selected_pairs) == 1:
    axes = [axes]

for i, (a, b, distance) in enumerate(selected_pairs):
    for j, item in enumerate([a, b]):
        img = Image.open(item["path"]).convert("RGB")

        axes[i][j].imshow(img)
        axes[i][j].axis("off")
        axes[i][j].set_title(
            f'{item["split"]} | pHash 거리: {distance}'
        )

plt.tight_layout()
plt.savefig(
    "duplicate_comparison.png",
    dpi=120,
    bbox_inches="tight"
)

plt.show()

print("유사 이미지 비교 완료!")
