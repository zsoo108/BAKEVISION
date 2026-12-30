# BAKEVISION CPU YOLO 14종 5차 실험 재현

운영 추론과 분리된 CPU 실험입니다. `data_audit.json`은 학습·검증·테스트 사진의 원본 경로, 촬영 그룹, SHA-256, 라벨 출처를 기록합니다. `class_mapping.csv`는 지역 YOLO 학습 클래스 ID와 기존 상품 ID를 대조합니다.

## 데이터

- 3차 실험의 검토된 객체 박스와 기존 8품목의 그룹 분할을 재사용했습니다. 신규 품목의 박스가 기존 사진의 일부 객체만 설명하는 경우 단일 객체 실험은 해당 박스 주변만 잘라 공급합니다. 실사 다중 객체 실험에는 기존 검토 대상 박스가 두 개 이상인 사진과 기존 검토가 완료된 COCO 트레이를 추가합니다. 기존 3차 사진 중 대상 품목만 주석한 사진에는 기타 상품이나 누락 박스가 있을 수 있습니다.
- `supplemental_boxes.json`은 학습에 사용하지 않은 실사 6장의 수동 추가 검토 박스입니다. `leakage_audit.json`은 SHA-256 및 dHash 거리 4 이하 검사 결과입니다. 검증·테스트 사이 유사 프레임 한 쌍의 테스트 쪽 사진은 최종 평가에서 제외했습니다.
- 합성 학습 이미지는 `data/paste`이며, 부모 이미지가 모두 학습 분할에 속합니다. 합성 반복 배치·혼합·붙은 빵·가림·각도·빈 트레이 검사는 별도 `data/stress`에 저장되며 부모 사진이 모두 테스트 분할에 속합니다.
- 실사 트레이 8장은 1~4차에서 사용한 평가 사진을 재사용합니다. 5차 학습과 단일 상품 평가에서는 제외했고 5차의 방식·해상도 선택 시에는 별도 트레이 검증 4장을 사용합니다. 일부 실사 트레이에는 대상 상품의 위치만 주석돼 있습니다.

## 실행

프로젝트 루트에서 PowerShell로 실행합니다.

```powershell
$experiment = 'experiments/yolo11n_bread14_round5_20261130'
../.venv/Scripts/python.exe -B "$experiment/prepare.py"
../.venv/Scripts/python.exe -B "$experiment/audit.py"
../.venv/Scripts/python.exe -B "$experiment/stress.py"
foreach ($variant in @('single','mosaic','paste','multi')) {
    ../.venv/Scripts/python.exe -B "$experiment/train_cpu.py" $variant
}
../.venv/Scripts/python.exe -B "$experiment/train_cpu.py" multi --freeze 0
../.venv/Scripts/python.exe -B "$experiment/benchmark.py" yolo11n8 --sizes 416 640
../.venv/Scripts/python.exe -B "$experiment/benchmark.py" multi_s416_f0_e5
../.venv_dino_clip/Scripts/python.exe -B "$experiment/precision_cpu.py"
../.venv/Scripts/python.exe -B "$experiment/benchmark.py" summary
```

학습 도중 작업이 중단되면 동일한 variant·해상도·동결층·예정 에폭 설정에 `--resume`을 붙여 해당 폴더의 `weights/last.pt`를 불러옵니다. 완료된 모델과 중간 체크포인트는 각 실험의 `runs/<설정>/weights/`에 있습니다. `results.csv`는 Ultralytics가 기록한 1~5 에폭 수치이고, `timings.jsonl`은 에폭별 실측입니다. 일부 초반 실행에서 최종 평가 콜백이 6번 에폭으로 기록될 수 있어 집계에서 1~5만 사용합니다.

## 지표의 범위

- 위치·품목은 IoU 0.50 이상에서 일대일로 대응시킵니다. 한 박스가 여러 실사 정답 면적의 50% 이상을 각각 덮으면 객체 병합으로 기록합니다. 위치-품목 동시 일치, 품목 수량, 중복과 미탐은 구분합니다.
- 가격은 기존 상품의 단가를 적용하며, 모든 상품 위치가 표시된 실사 트레이 4장에서만 평균 절대오차를 집계합니다. 운영 14종 범위의 지표와 기존 8종 범위의 지표를 각자 기록합니다.
- Precision과 Recall은 클래스별 PR 곡선의 최대 평균 F1 지점에서 산출한 값을 평균합니다. mAP는 실제 정답이 있는 클래스만 평균합니다. POS 지표는 공통 탐지 점수 기준 0.25에서 산출합니다. DINO 점수와 YOLO 점수는 서로 다른 척도입니다.
- YOLO 프레임 시간에는 이미지 디코드와 모델 추론·후처리가 포함됩니다. 웹캠 재생값은 실제 코드의 750ms 캡처 간격과 한 요청만 허용하는 규칙을 사진 재생으로 근사한 값입니다. JPEG 변환과 PNG 주석을 포함하며 물리 카메라, 브라우저, HTTP 비용은 포함하지 않습니다. RSS는 CPU 프로세스의 실행 중 최대 사용량을 샘플링한 값입니다.

