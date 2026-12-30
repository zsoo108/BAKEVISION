# BAKEVISION YOLO26n 실사 보강 파일럿

## 준비된 입력

- 기존 로컬 체크포인트 `models/yolo26n_best.pt`. Sha-256은 `pilot_config.json`과 기존 독립 평가 기록에서 일치합니다.
- `BAKEVISION_YOLO26n_real_finetune_1384.zip`. 기존 실사 학습 1,179장, 합성 200장, 승인 실사 5장, 기존 검증 257장입니다. 독립 평가 사진은 ZIP에 포함하지 않습니다.

후보 5장은 학습 전체의 0.36%이며, 접촉 또는 가림 사례는 3장으로 약 0.22%입니다. 두 단일 크롭은 접촉 장면 학습에 직접 기여하지 않습니다. 새 사진을 별도로 발견하지 못했습니다. 기존 후보 출처는 Flickr와 Roboflow이며, 평가 원본의 Andrew Malone Flickr 계정과 일치하는 출처나 원본 SHA-256은 관찰되지 않았습니다. 다른 각도에서 촬영된 동일 장면을 지문·출처 검사로 모두 배제할 수는 없습니다.

## Google Colab에서 실행

1. Drive에 `MyDrive/BAKEVISION/yolo26_real_finetune/inputs`를 만들고 위의 ZIP과 `yolo26n_best.pt`를 올립니다.
2. `BAKEVISION_YOLO26n_real_finetune.ipynb`를 열고 GPU 런타임을 선택합니다.
3. 셀을 위에서부터 실행해 SHA-256, GPU, 8종 클래스, 1,384/257장 출력을 확인합니다.
4. 마지막 셀의 `RUN_TRAINING = True`로 바꿔 그 셀을 실행합니다. 초기 가중치에서 시작하는 5 epoch 파일럿이며, 이전 최적화 상태는 불러오지 않습니다. 배치 8, 입력 640, seed 42, AdamW, lr0 0.0003, FP32입니다. Mosaic·MixUp·Copy-Paste를 끄고 기본 운영 검증과 구분합니다.
5. `MyDrive/BAKEVISION/yolo26_real_finetune/runs/yolo26n_real5_<UTC timestamp>/weights/best.pt`를 로컬의 새 경로에 저장합니다. 이 폴더에 실행 설정과 지표도 남습니다.

## 기존 모델과 비교

기존 BAKEVISION 루트에서 실행합니다. 같은 CPU와 라이브러리에서 기준 모델과 실험 모델을 연속 실행합니다. 기존 평가 매니페스트와 정답, 신뢰도 0.25, 입력 640, IoU 매칭 0.5, 중복 IoU 0.9, CPU 4스레드/3회 측정을 재사용합니다.

```powershell
..\.venv\Scripts\python.exe -B experiments/yolo26_real_finetune_pilot/compare_pilot.py --candidate <downloaded-best.pt-path> --output experiments/yolo26_real_finetune_pilot/final_eval
```

`comparison.json`에서 위치 일치, 품목 일치, 병합 박스, 중복 쌍, 제외 영역 중첩, 크루아상 수량 오차를 함께 비교합니다. 검증 257장의 학습 로그는 체크포인트 선정용입니다. 독립 실사 한 장은 설정 확정 뒤 사례 확인에만 사용합니다. 해당 결과로 설정을 반복 조정하지 않습니다.

기존 기준 기록에서 정답 3개 중 개별 위치 일치 0개, 병합 1개, 크루아상 수량 오차 -2였습니다. 파일럿에서 수치가 좋아지더라도 실사 한 장만으로 성능 향상을 일반화하기 어렵습니다. 5장 파일럿에는 동일 설정의 데이터 미추가 대조군이 없으므로 데이터 추가만의 효과를 분리할 수 없습니다.

