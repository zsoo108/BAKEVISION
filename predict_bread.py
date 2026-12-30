
from pathlib import Path
from ultralytics import YOLO

# 학습한 모델 불러오기
model = YOLO("models/best.pt")

# 테스트 이미지 경로
image_path = Path("test_bread.jpg")

if not image_path.exists():
    raise FileNotFoundError(
        "test_bread.jpg 파일을 프로젝트 폴더에 넣어주세요."
    )

# 이미지에서 빵 탐지
results = model.predict(
    source=str(image_path),
    conf=0.25,
    imgsz=640,
    save=True,
    project="runs/predict",
    name="bread_test"
)

# 탐지 결과 출력
for result in results:
    print("\n===== 빵 인식 결과 =====")

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        bread_name = result.names[class_id]

        print(
            f"{bread_name}: {confidence:.2%}"
        )

    print("탐지한 빵 개수:", len(result.boxes))
