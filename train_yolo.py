
from pathlib import Path
import multiprocessing
import torch
from ultralytics import YOLO


def main():
    # 1. 데이터셋 경로
    data_yaml = Path("data/bread_clean/data.yaml").resolve()

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"데이터셋 파일이 없습니다: {data_yaml}"
        )

    # 2. GPU 사용 가능 여부 확인
    device = 0 if torch.cuda.is_available() else "cpu"

    print("학습 장치:", device)
    print("데이터셋:", data_yaml)

    # 3. 사전학습 YOLO 모델 불러오기
    model = YOLO("yolo11n.pt")

    # 4. 첫 번째 학습
    model.train(
        data=str(data_yaml),
        epochs=10,
        imgsz=640,
        batch=4,
        device=device,
        workers=0,
        project="runs/bakery",
        name="yolo11n_baseline",
        seed=42,
        plots=True
    )

    print("첫 번째 YOLO 학습 완료!")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
