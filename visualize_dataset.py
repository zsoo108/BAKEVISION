
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import yaml

DATA_DIR = Path("data/bread")

with open(DATA_DIR / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
image_dir = DATA_DIR / "train/images"
label_dir = DATA_DIR / "train/labels"

# 빵 종류별 이미지 저장
class_images = {i: [] for i in range(len(names))}

for label_path in sorted(label_dir.glob("*.txt")):
    image_path = next(
        (
            image_dir / f"{label_path.stem}{ext}"
            for ext in [".jpg", ".jpeg", ".png"]
            if (image_dir / f"{label_path.stem}{ext}").exists()
        ),
        None
    )

    if image_path is None:
        continue

    for line in label_path.read_text(encoding="utf-8").splitlines():
        class_id = int(line.split()[0])

        if image_path not in class_images[class_id]:
            class_images[class_id].append(image_path)

# 8종 × 3장 = 총 24장 시각화
fig, axes = plt.subplots(
    len(names), 3, figsize=(12, 28)
)

for class_id, name in enumerate(names):
    selected = class_images[class_id][:3]

    for col in range(3):
        ax = axes[class_id, col]
        ax.axis("off")

        if col >= len(selected):
            continue

        image_path = selected[col]
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)

        w, h = img.size
        label_path = label_dir / f"{image_path.stem}.txt"

        for line in label_path.read_text().splitlines():
            values = list(map(float, line.split()))
            cid, xc, yc, bw, bh = values

            x1 = (xc - bw / 2) * w
            y1 = (yc - bh / 2) * h
            x2 = (xc + bw / 2) * w
            y2 = (yc + bh / 2) * h

            draw.rectangle(
                [x1, y1, x2, y2],
                outline="red",
                width=4
            )

            draw.text(
                (x1, max(0, y1 - 15)),
                names[int(cid)],
                fill="red"
            )

        ax.imshow(img)
        ax.set_title(name)

plt.tight_layout()
plt.savefig("all_bread_preview.png", dpi=120)
plt.show()

print("8종 빵 시각화 완료!")
