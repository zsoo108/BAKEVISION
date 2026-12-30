
from pathlib import Path
from PIL import Image, ImageOps
import yaml

DATA_DIR = Path("data/bread_clean")
IMAGE_DIR = DATA_DIR / "test/images"
LABEL_DIR = DATA_DIR / "test/labels"

with open(DATA_DIR / "data.yaml", encoding="utf-8") as f:
    names = yaml.safe_load(f)["names"]

# 테스트할 빵 종류
target_classes = [
    "bagel",
    "croissant",
    "saltbread",
    "soboro"
]

selected = {}

for image_path in sorted(IMAGE_DIR.glob("*.jpg")):
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        continue

    lines = label_path.read_text().splitlines()

    if len(lines) != 1:
        continue

    class_id = int(lines[0].split()[0])
    class_name = names[class_id]

    if class_name in target_classes and class_name not in selected:
        selected[class_name] = image_path

# 4장의 이미지를 하나로 합치기
canvas = Image.new("RGB", (1000, 1000), "white")

positions = [
    (0, 0),
    (500, 0),
    (0, 500),
    (500, 500)
]

for i, name in enumerate(target_classes):
    if name not in selected:
        print(f"이미지 없음: {name}")
        continue

    img = Image.open(selected[name]).convert("RGB")
    img = ImageOps.fit(img, (500, 500))

    canvas.paste(img, positions[i])

canvas.save("test_bread.jpg")

print("테스트 이미지 생성 완료!")
print("저장 위치: test_bread.jpg")
