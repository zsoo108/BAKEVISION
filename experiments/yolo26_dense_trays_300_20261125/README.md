# BAKEVISION 밀집 트레이 YOLO26n 파일럿

실사 Train 1,179장과 트레이 합성 298장을 합쳐 Train 1,477장으로 구성했습니다. Valid는 기존 실사 257장입니다. 독립 실사 평가 사진과 Test 이미지 251장은 학습 ZIP에 포함하지 않았습니다.

- 합성 후보 300장 중 트레이 안쪽 테두리를 넘어간 197번과 216번을 제외했습니다. 작업 폴더의 `images/` 및 `instance_masks/`에 남겨두고 `visual_review.csv`에 사유를 기록했습니다.
- 채택된 개별 객체 1,594개의 좌표는 회전과 원근 변환 후 최상위 인스턴스가 소유한 픽셀 경계에서 구했습니다. 가려진 빵은 보이는 부분만 라벨링했습니다. `labels/`와 `annotations.coco.json`에서 확인할 수 있습니다.
- 기존 8종 클래스 ID를 유지했습니다. 식빵은 포장을 분리한 승인 마스크가 없어 기존 실사로만 포함했습니다.
- `source_assets.json`과 `attribution/`에 합성 원본과 출처를 기록했습니다. 카메라 각도와 조명을 변형했지만 배경은 기존 절차적 트레이 12종, 크루아상은 기존 검수 마스크 6종을 재사용했습니다. 실제 혼합 트레이 개선은 별도 평가가 필요합니다.
- `review/`에 전체 검수 시트와 대표 오버레이를 저장했습니다. 청록색은 크루아상이며 숫자는 인스턴스 번호와 클래스 ID입니다.

## Colab

1. Google Drive의 `MyDrive/BAKEVISION/`에 `BAKEVISION_YOLO26n_dense_trays_300_inputs.zip`과 기존 `models/yolo26n_best.pt`를 업로드합니다.
2. `BAKEVISION_dense_tray_pilot.ipynb`를 열고 GPU 런타임을 선택합니다.
3. 셀을 순서대로 실행해 체크섬과 이미지·라벨 수가 일치하는지 확인합니다.
4. 학습할 때만 `RUN_TRAINING = True`로 바꾸고 마지막 코드 셀을 실행합니다. 5에폭 결과는 `MyDrive/BAKEVISION/yolo26_dense_tray_experiments/`의 새 하위 폴더에 저장됩니다.

로컬에서 데이터 준비 셀을 검증했습니다. CUDA는 사용할 수 없었고 파일럿 학습은 실행하지 않았습니다.

## 출력 확인

노트북의 `Pilot outputs`는 실행 폴더입니다. 학습 로그의 최종 `Validating …/weights/best.pt`와 Drive의 다음 경로에서 최적 검증 체크포인트를 확인할 수 있습니다.

`MyDrive/BAKEVISION/yolo26_dense_tray_experiments/dense_pilot_<UTC시간>/weights/best.pt`

ZIP과 초기 가중치는 Drive의 `MyDrive/BAKEVISION/`에 서로 나란히 둡니다. 초기 가중치 파일명은 `yolo26n_best.pt`입니다. 파일이 없으면 준비 셀의 `FileNotFoundError`에 경로가 표시됩니다.

## 학습 후 개발용 실사 사례 비교

파일럿의 `best.pt`를 로컬 실험 폴더에 `yolo26n_dense298_best.pt`로 저장합니다. 프로젝트 루트의 PowerShell에서 실행합니다.

```powershell
..\.venv\Scripts\python.exe -B experiments/yolo26_dense_trays_300_20261125/compare_dense_pilot.py --candidate experiments/yolo26_dense_trays_300_20261125/yolo26n_dense298_best.pt --output experiments/yolo26_dense_trays_300_20261125/development_comparison
```

기존 YOLO26n과 실사 5장 파인튜닝 모델은 체크포인트 SHA-256에 일치하는 보존 결과를 사용합니다. 신규 체크포인트는 기존 평가 스크립트로 실행합니다. 동일 평가 이미지와 설정을 확인한 뒤 개별 위치·품목 일치, 병합, 미탐·오탐, 크루아상 수량 오차, CPU 추론 중앙값을 `comparison.json`에 기록합니다. 제외 영역에 해당하는 예측은 오탐 계산에서 제외하며 병합은 별도 열에도 기록합니다.

반복 사용한 실사 사진 1장은 개발용 사례입니다. 일반화 성능은 학습 및 설정 선택에 사용한 장면과 촬영 그룹이 겹치지 않는 새로운 실사 테스트셋에서 확인합니다. 실사 5장 실험과 이번 파일럿은 학습 배치와 데이터 구성이 달라 결과 차이 전체를 신규 합성 이미지의 효과로 해석할 수 없습니다.
