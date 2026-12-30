# BAKEVISION 독립 실사 트레이 평가

프로젝트 루트에서 PowerShell 명령을 실행한다. 촬영과 라벨링은 `../.venv`, 모델 비교는 PyTorch·Transformers가 설치된 `../.venv_dino_clip`을 사용한다.

## 촬영 및 라벨링

실제 POS 웹캠의 높이와 화각을 유지한다. 카메라가 점유돼 있으면 POS 화면의 카메라를 중지한 후 촬영 도구를 사용한다. 실제 POS와 해상도가 같은지 등록 시 `record.json`의 원본 크기로 확인한다. POS에서 이미 저장한 원본 프레임도 가져올 수 있다.

```powershell
..\.venv\Scripts\python.exe experiments/rtdetr_live_trays/collect.py capture --session shop-a-01 --camera 0
..\.venv\Scripts\python.exe experiments/rtdetr_live_trays/collect.py import "D:\photos\tray.jpg" --session shop-a-01 --captured-at "2026-11-20T12:30:00+09:00"
..\.venv\Scripts\python.exe experiments/rtdetr_live_trays/collect.py list
..\.venv\Scripts\python.exe experiments/rtdetr_live_trays/collect.py label TRAY_ID
```

촬영 창에서 Space로 저장, Esc로 취소한다. 사진 가져오기는 PNG/JPEG 원본 바이트를 복사한다. 가져온 사진은 촬영 시각을 입력하고, 카메라에서 찍으면 한국 시간으로 자동 기록한다. 원본과 메타데이터는 `dataset/<고유 ID>/`에 저장된다. 동일 파일은 등록을 막고 dHash 거리 6 이하 후보를 세션 정보와 함께 표시한다. 각 후보가 같은 배치인지 눈으로 확인한다.

라벨 창에서 상품을 고르고 마우스로 빵 하나마다 박스를 드래그한다. 화면의 8종 이름을 사용하고, 나머지는 `unsupported` 선택 후 실제 이름(예: `chocolate_muffin`)을 입력한다. 서로 닿거나 겹쳐도 각각 보이는 부분을 박스로 표시한다. 잘못 그렸으면 마지막 박스를 되돌린다. 수량을 대조한 다음 **Save complete**를 누르면 `labels.json`에 좌표와 실제 수량이 남는다. 빈 트레이는 확인 후 박스 0개로 저장한다.

## 첫 촬영 체크리스트

- 최소 3개 세션에서 24장으로 시작한다. 빵 1–2개, 3–5개, 6–8개가 놓인 트레이를 각 8장 목표로 한다.
- 위 구간에 여러 품목 혼합, 동일 상품 반복, 맞닿음, 부분 가림을 섞는다. 크루아상 **정확히 3개**인 트레이는 6장 이상을 목표로 하고, 분리·접촉·가림과 초코머핀 혼합을 포함한다.
- 미지원 상품이 포함된 트레이를 6장 이상 확보한다. 조명·방향을 바꾸되 같은 배치의 연사·재촬영은 한 장만 고른다.
- Train·Valid·Test나 기존 개발용 자료를 재등록하지 않는다. 사람 검수로 장면·라벨을 확인한 뒤 `evaluation_ids.txt`에 고른 ID를 한 줄씩 기록해 목록을 고정한다.

## B/B+ 비교 실행

기존 B의 기본 참조는 프로젝트의 `artifacts/rtdetr_ab_final_analysis_20261120/extracted/rtdetr_real_synthetic/best_epoch_15/`다. B+는 Colab Drive의 `MyDrive/BAKEVISION/rtdetr_bplus_results/rtdetr_bplus/best_epoch_04/`를 내려받아 `experiments/rtdetr_live_trays/checkpoints/best_epoch_04/`에 놓는다. 두 폴더 각각에 `model.safetensors`, `config.json`, `preprocessor_config.json`이 필요하다. 평가 ZIP과 재개용 `resume.pt`는 추론 체크포인트로 사용하지 않는다.

```powershell
..\.venv_dino_clip\Scripts\python.exe experiments/rtdetr_live_trays/evaluate.py --trays experiments/rtdetr_live_trays/evaluation_ids.txt --output experiments/rtdetr_live_trays/first_comparison.json
```

두 체크포인트를 동일 장치에서 순차 실행한다. 전처리 설정의 일치를 확인하고 640×640, 점수 0.25, 추가 NMS 없음으로 고정한다. 서로 다른 별도 파일 경로는 `--b`, `--bplus`로 지정할 수 있다. 누락 파일은 명시하고 평가를 중단한다.

결과에는 이미지별 원시 예측 박스와 처리 시간, 개별 위치 일치율, 위치가 맞은 지원 빵의 분류 정확도, 품목별 수량 오차와 평균 절대 오차, 전체 트레이 완전 일치율 및 지원 품목만의 일치율을 기록한다. 정답 크루아상이 3개인 사진의 수량 일치 건수는 따로 집계한다. 위치 매칭은 IoU 0.50의 일대일 대응이며, 정답 둘 이상을 각각 면적 50% 이상 덮는 병합 박스는 개별 위치 일치에서 제외한다. 상호 IoU 0.90 이상은 중복 쌍으로 센다. 미지원에 개별 매칭되거나 미지원만 함께 덮은 지원 라벨은 잘못된 결제 후보이며, 지원과 미지원이 섞인 병합 박스는 별도 집계한다. 실제 결제는 발생하지 않는다. 시간은 워밍업 후 전처리·추론·후처리를 포함한다.
