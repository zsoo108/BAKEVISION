# BAKEVISION CPU 기반 CLIP 분류 실험

이 폴더는 별도 오프라인 실험입니다. 운영 POS는 여기의 분류기를 불러오지 않습니다.

## 재현

프로젝트 루트 PowerShell에서 순서대로 실행합니다.

```powershell
$experiment = 'experiments/clip_cpu_bread20_20261130'
& ..\.venv\Scripts\python.exe -B "$experiment/prepare.py"
& ..\.venv_dino_clip\Scripts\python.exe -B "$experiment/features.py" --extras "$experiment/extras.json" --batch 16 --threads 4
& ..\.venv\Scripts\python.exe -B "$experiment/compare.py"
& ..\.venv_dino_clip\Scripts\python.exe -B "$experiment/tray_features.py"
& ..\.venv\Scripts\python.exe -B "$experiment/tray_compare.py"
```

- `prepare.py`는 기존 단일 사진의 원본 해시·라벨·장면 그룹을 확인하고, 공개 실사 후보에서 선택·검수한 영역의 출처와 라이선스를 `extras.json`에 기록합니다. 추가 실사에서는 같은 원본 이미지의 크롭과 같은 저자의 사진을 분할 사이에 공유하지 않습니다. 전체 신규 후보 목록이나 과거 프로젝트의 운영 학습 승인 값을 변경하지 않습니다.
- `features.py`는 등록된 기존 CLIP ViT-B/32를 CPU 평가 모드에서 가중치를 동결해 사용합니다. 재실행할 때 가중치·전처리 파일의 해시와 원본 해시·크롭 좌표가 일치하는 완성 벡터를 재사용합니다. 중단 시 같은 명령으로 재개합니다. 배치 크기와 스레드 수는 실행 옵션으로 조절합니다.
- `compare.py`는 동일 Train 임베딩과 클래스 균형 가중치로 4개 분류기를 학습합니다. Validation Macro F1로 후속 트레이 실험 분류기를 선택하고 Test는 별도로 평가합니다. 20개 프롬프트를 유지한 기존 Zero-shot과 학습에 포함된 ID만 후보로 제한한 Zero-shot을 각각 기록합니다. Macro 지표는 실제 Test 표본이 있는 클래스에 대해 집계합니다.
- `tray_features.py`는 기존 정밀 인식과 같은 DINO 기본 설정으로 실사에 한 번씩 박스를 만들고, 실제 정답 박스 크롭을 독립 평가용으로 보관합니다. 두 분류 방식에서 공유하는 특징은 DINO 예측 박스의 크롭에서 추출합니다. `tray_compare.py`는 동일 박스에서 품목과 수량을 비교합니다. 학습 범위 밖의 클래스도 남기는 혼합 방식은 Zero-shot 1위가 학습 범위 밖일 때 Zero-shot 결과를 유지하고, 그 외에는 검증에서 선택한 분류기를 사용합니다.
- 트레이 평가에서 정답 두 개 이상의 각 면적을 50% 이상 덮는 박스는 병합으로 잡아 정상 일치에서 제외합니다. 나머지는 클래스와 무관하게 IoU 0.5 이상으로 일대일 매칭합니다. 이미 매칭된 정답과 IoU 0.5 이상인 여분의 박스를 중복으로 집계합니다. 미탐은 매칭되지 않은 정답입니다. 공개 사진 한 장의 미확인 페이스트리는 평가 제외 영역이며, 이 사진의 수량 오차는 크루아상만 계산합니다.

## 산출물

| 파일 | 내용 |
|---|---|
| `dataset.json`, `extras.json`, `data_audit.json` | 고정 분할 및 출처·권리·라벨 확인 |
| `embeddings.npz`, `extraction_*.json`, `cache/` | 임베딩·추출 시간 및 재개 캐시 |
| `classifiers/*.joblib` | 4개 경량 분류기 |
| `model_comparison.csv`, `per_product.csv`, `confusion_*.csv` | 검증/시험 지표, 클래스별 성능과 혼동행렬 |
| `tray_reference_crops/`, `tray_embeddings.npz` | 실제 트레이의 정답 크롭과 공용 검출 박스 특징 |
| `tray_detections.json`, `tray_comparison.csv`, `tray_evaluation.json` | 트레이별 박스·분류·시간·수량 평가 |
| `REPORT.md` | 실측 결과 및 적용 판단 |
