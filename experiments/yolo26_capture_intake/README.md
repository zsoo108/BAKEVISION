# BAKEVISION 실사 트레이 수집

## 1. 촬영

한 트레이에서 개별 빵을 분리하는 것이 목표입니다. 첫 배치는 서로 다른 실제 배치 20~30개로 구성합니다.

| 장면 | 우선 수량 |
| --- | ---: |
| 크루아상 2~5개가 서로 닿지만 각 빵의 윤곽을 구분할 수 있음 | 8~12 |
| 크루아상의 일부가 다른 빵에 가려짐 | 5~8 |
| 빵 사이가 좁거나 크루아상과 지원 품목이 섞여 있음 | 7~10 |

위에서 찍은 장면과 비스듬히 찍은 장면을 모두 넣고 조명, 트레이, 배경, 배치를 바꿉니다. 같은 빵을 같은 위치에서 각도만 바꿔 재촬영했다면 같은 `capture_group`을 유지하고 대표 사진 한 장만 승인합니다. 한 사진에서 여러 빵의 접촉 여부와 가림 여부를 모두 기록할 수 있습니다.

## 2. 입력과 라벨

1. 촬영한 사진의 작업 복사본을 `input/images`에 넣습니다. JPG, PNG, WebP를 지원합니다. EXIF 회전이 남아 있으면 작업 복사본에서 회전을 픽셀에 적용한 뒤 라벨링합니다.
2. `capture_manifest.csv`에 사진 이름, 촬영 그룹, 촬영일시, 시점, 조명, 트레이·배경, 화면에 보이는 빵 개수, 크루아상 개수를 기록합니다. `contact`와 `occlusion`은 각각 `yes` 또는 `no`입니다.
3. `input/labels`에 이미지와 어간이 같은 YOLO TXT를 저장합니다. 예를 들어 `tray_001.jpg`에는 `tray_001.txt`가 대응합니다. 한 줄은 `class_id x_center y_center width height`이며 좌표는 0~1 정규화 값입니다. `class_map.json`의 기존 클래스 ID를 사용합니다. 접촉해도 빵 하나당 개별 박스를 그립니다. 가림으로 경계를 판단할 수 없거나 미지원 빵을 프레임에 남긴 경우 보류합니다.
4. 초기 판정은 `hold`로 기록합니다. 오버레이와 실제 개수를 확인한 뒤 업로드에 사용할 대표 사진의 `review_complete=yes`, `unsupported_present=no`, `decision=approve`를 설정합니다. 제외할 사진은 `exclude`로 기록합니다. 검수 완료는 사람이 판단합니다.

## 3. 검사 및 통합

프로젝트 루트에서 실행합니다.

```powershell
..\.venv\Scripts\python.exe -B experiments/yolo26_capture_intake/capture_intake.py review
```

`runs`에 실행별 JSON, CSV, 오버레이를 생성합니다. 포맷, 클래스, 좌표, 객체 수, 동일 박스, 촬영 그룹, 기존 데이터·이번 배치 중복 후보를 확인합니다. 기존 지문 인덱스를 재사용하고 그 이후 추가된 이미지와 독립 실사 평가 원본의 SHA-256을 확인합니다. 기존 인덱스가 생성된 후 같은 경로의 파일을 바꿨다면 해당 인덱스를 갱신해야 합니다. 화면 전체 지문은 각도나 크롭이 크게 바뀐 중복을 놓칠 수 있으므로 동일 촬영 그룹 표시가 필요합니다.

```powershell
..\.venv\Scripts\python.exe -B experiments/yolo26_capture_intake/capture_intake.py stage --output experiments/yolo26_capture_intake/staged_v1
```

이 명령은 기존 YOLO26n 준비 절차를 재사용하고 새 폴더에만 사본을 만듭니다. 기존 실사 train 1,179장과 합성 train 200장에 이전 승인 실사 5장과 새로 승인된 촬영 그룹을 추가하며, 기존 검증 257장을 사용합니다. `capture_sources.json`에서 추가한 이미지와 촬영 그룹을 추적할 수 있습니다. 독립 실사 평가 사진은 반입하지 않습니다. `staged_v1`은 학습 입력 준비 결과이고, 모델 학습 명령은 실행하지 않습니다.

