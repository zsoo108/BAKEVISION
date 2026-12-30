# YOLO26n 학습 및 독립 실사 비교 기록

## 실행 상태

- 로컬에서 기존 합성 ZIP과 실사 A/B ZIP의 구성 및 클래스 표를 확인했다. 사전 검증 결과는 Train 실사 1,179장·합성 200장, Valid 실사 257장이다. 독립 테스트 이미지는 학습에 복사하지 않았다.
- 공식 Ultralytics v8.4.0 배포 자산 yolo26n.pt를 별도 평가 폴더에 받아 로컬 Ultralytics 8.4.211에서 COCO 80종 탐지 가중치로 로딩했다. 공식 가중치의 로컬 파일 SHA-256은 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef다.
- 로컬 PyTorch는 CPU 전용이다. 인증된 Colab GPU 런타임을 연결할 수 없어 학습 0에폭이다. 학습된 best.pt, YOLO26n 검증 mAP, 독립 실사 비교 수치는 없다. 폴더에 있는 yolo26n.pt는 사전학습 시작 가중치다.
- 기존 Colab 노트북 설정은 YOLO26n, 8종, 30에폭, 640, 배치 8, seed 42, GPU 0이다. 노트북의 학습 셀에서 활성화한 후 결과는 Drive의 MyDrive/BAKEVISION/yolo26_experiments/yolo26n_bread8_<실행시각>/ 아래에 저장되도록 구성되어 있다. 학습된 체크포인트는 그 안의 weights/best.pt이다.

## 독립 실사 기준값

평가 manifest에 등록된 실사는 크루아상 3개가 있는 사진 1장이다. 나머지 품목과 전체 SKU 정확도는 이 자료로 평가할 수 없다. 신뢰도 0.25, 개별 매칭 IoU 0.50, 중복 쌍 IoU 0.90을 적용했다. 정답 2개 이상의 각각 50% 이상을 덮은 예측 박스를 병합으로 잡고 개별 매칭에서 제외했다. 입력 목표 크기 640에서 각 엔진의 기본 전처리를 사용했다. 속도는 CPU 4스레드에서 워밍업 후 3회의 중앙값이며 전처리·후처리를 포함한다.

| 모델 | 개별 위치 | 위치와 품목 일치 | 병합 | 중복 쌍 | 크루아상 수량 오차 | CPU 중앙값 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 YOLO11 | 0/3 | 0/3 | 1 | 0 | -2 | 109.5 ms |
| RT-DETR B+ | 0/3 | 0/3 | 1 | 0 | -1 | 902.4 ms |
| 학습된 YOLO26n | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |

YOLO26n 학습이 완료되면 같은 PC의 프로젝트 루트에서 별도 경로를 지정한다.

```powershell
..\.venv\Scripts\python.exe experiments/yolo26_real_comparison/compare_real.py --engine yolo26 --weights <학습결과의-best.pt-전체경로> --output experiments/yolo26_real_comparison/yolo26.json
```

독립 실사의 기존 원본·정답·체크포인트 파일은 읽기 전용으로 사용했다. YOLO26n의 POS 교체 판단은 동일 비교 후 진행한다.

