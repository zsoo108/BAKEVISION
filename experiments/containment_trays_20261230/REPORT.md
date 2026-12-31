# 여러 빵을 감싼 박스가 남으면 어떤 일이 생기나?

2026-12-30 · 실사 10장 신규 추론 · 기존 크루아상 개발 사진 제외 · CPU 4스레드

**90% 포함 규칙을 그대로 적용하면 실제 빵을 놓친다.** 크루아상 3개와 초코머핀 6개가 있는 사진에서 큰 박스 2개가 개별 후보 8개를 제거했다. 정탐은 8개에서 1개로 줄었다. 한 박스가 둘 이상을 제거하는 경우 해당 묶음을 통째로 남기는 보류안에서는 이 8개를 모두 유지했다. 보류안은 실패 사례를 확인한 뒤 설계해 같은 자료에서만 검증했다.

![에그타르트 일부를 크루아상으로 잘못 센 사례](../../docs/portfolio_media/09_containment.png)

[Egg Tarts with Puff Pastry · See-ming Lee](https://commons.wikimedia.org/wiki/File:Egg_Tarts_with_Puff_Pastry.jpg) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · 박스와 설명 추가. 오른쪽 에그타르트 일부에 붙은 별도 크루아상 박스는 두 방식 모두 제거했다.

## 1. 실사 비교

같은 DINO + CLIP 완화 설정의 예측에서 세 가지 결과를 비교했다. 목표는 원래 맞힌 빵을 놓치지 않으면서 오탐과 품목별 수량 오차를 줄이는 것이다.

| 평가 범위 | 규칙 | 전체 후보 | 위치·품목 정탐 | 오탐 | 놓친 정답 | 수량 절대오차 합 |
|---|---|---:|---:|---:|---:|---:|
| 운영 품목 전체 5장 | 제거 전 | 46 | 27/34 | 15 | 7 | 16개 |
| 운영 품목 전체 5장 | 90% 제거 | 32 | 20/34 | 9 | 14 | 19개 |
| 운영 품목 전체 5장 | 보류안 | 40 | 27/34 | 9 | 7 | 14개 |
| 지정 품목만 5장 | 제거 전 | 69 | 31/33 | 7 | 2 | 5개 |
| 지정 품목만 5장 | 90% 제거 | 57 | 31/33 | 1 | 2 | 1개 |
| 지정 품목만 5장 | 보류안 | 65 | 31/33 | 3 | 2 | 1개 |

전체 후보는 비활성 상품과 채점 범위 밖의 박스도 센다. 첫 그룹의 정답 객체 36개 중 2개는 비활성 상품이다. 두 번째 그룹은 정답이 있는 특정 품목만 채점했다. 10장 합계는 이 두 평가 범위에서 정탐 58 → 51 → 58개, 오탐 22 → 10 → 12개, 수량 절대오차 합 21 → 20 → 15개다. 매장 전체 성능으로 일반화할 수 없다.

| 사진 | 채점 대상 | 정탐 전 → 90% → 보류 | 오탐 전 → 90% → 보류 |
|---|---|---|---|
| 혼합 8개 | 운영 6개 | 3 → 3 → 3 | 6 → 4 → 4 |
| 크루아상과 머핀 | 9개 | 8 → 1 → 8 | 2 → 2 → 2 |
| 에그타르트 접시 | 3개 | 3 → 3 → 3 | 1 → 0 → 0 |
| 시나몬롤 팬 | 8개 | 7 → 7 → 7 | 4 → 2 → 2 |
| 프레첼 팬 | 8개 | 6 → 6 → 6 | 2 → 1 → 1 |
| 혼합 트레이 | 소금빵 2개만 | 0 → 0 → 0 | 3 → 1 → 3 |
| 초코머핀 | 4개만 | 4 → 4 → 4 | 2 → 0 → 0 |
| 프레첼 | 2개만 | 2 → 2 → 2 | 0 → 0 → 0 |
| 에그타르트 트레이 | 22개만 | 22 → 22 → 22 | 0 → 0 → 0 |
| 시나몬롤 | 3개만 | 3 → 3 → 3 | 2 → 0 → 0 |

## 2. 방법과 한계

- [이전 실험의 규칙](../slimsam_tray_20261230/compare.py)을 재사용했다. 면적이 큰 박스부터 남기고 작은 박스 면적의 90% 이상이 이미 남긴 박스에 포함되면 작은 박스를 지운다. 품목과 정답은 이 결정에 사용하지 않았다.
- **보류안**은 한 박스가 2개 이상을 제거할 경우 해당 박스와 자식 후보를 모두 보존한다. 3장의 6개 묶음에서 16개를 복원했다. 실제 직원의 검수 결과는 측정하지 않았다. 보류로 오탐 2개도 돌아왔다.
- [기존 트레이 채점 기준](../clip_cpu_bread20_20261130/tray_compare.py)에 맞춰 정답 2개 이상의 면적을 각각 절반 이상 가리는 병합 박스는 일치에서 제외했다. IoU 0.5 이상을 큰 순서로 일대일 대응한 뒤 품목까지 맞으면 정탐이다. 미대응·비병합 박스 중 절반 이상이 제외 영역이면 채점에서 뺐다. 오탐은 평가 대상 품목의 예측 중 정탐이 아닌 개수다. 수량 오차는 사진별·품목별 예측과 정답 차이의 절댓값을 더했다.
- 실사에서 서로 다른 정답 박스의 작은 쪽 포함 비율은 최대 약 38%였다. 모의 박스로 확인한 결과, 큰 빵 하나에 실제 작은 빵 **하나만** 포함된 경우 보류안으로도 작은 빵이 사라졌다. 이 사례와 실제 빈 트레이를 추가로 확보하기 전에는 자동 제거를 운영에 적용하지 않는다.
- 합성 빈 트레이 2장(기존 5차 실험의 640×480 배경 그림)은 모든 방식에서 후보 0개였다. 실사 합계에서 제외했다. [보조 검산](archive.py)으로 과거 YOLO 훈련에 쓰인 별도 공개 크루아상 실사 3장의 저장된 DINO 출력을 확인했다. 90% 제거 전후 크루아상 정탐은 9/10으로 같았고 오탐은 4개에서 1개로 줄었다. 이 3장도 주 결과에 포함하지 않았다.

## 3. 자료와 재현

- 5차 자료 목록 `experiments/yolo11n_bread14_round5_20261130/data_audit.json`에서 이전 기준 사진과 비활성 소시지빵 단독 평가 사진을 제외했다. 이미지 해시를 대조했고 이전 실험에서 사용한 사진이므로 미사용 최종 시험셋은 아니다.
- 로컬 검토 사진 3장의 정답은 `experiments/clip_cpu_bread20_20261130/tray_detections.json`에서 가져왔다. 여러 종류가 보이지만 소금빵 2개만 주석된 사진은 지정 품목으로 처리했다. 공개 사진 7장은 `experiments/clip_cpu_bread14_round3_20261130/validation_boxes.json`과 `data/bread20_intake_20261130/holdout_annotations.json`이 기준이다. 출처는 같은 데이터 폴더의 `intake_manifest.json`에 있다.
- 추론은 `models/dino-clip/{dino,clip}`, Torch 2.8.0+cpu, Transformers 4.50.0을 사용했다. DINO 점수 0.15, 텍스트 0.20, 면적 상한 0.30, NMS IoU 0.55, 상대 면적 계수 0.15를 고정했다. 학습, 외부 API, 운영 모델·결제 변경은 없다.

Windows PowerShell의 `AI_Bakery_POS`에서 기존 로컬 자료로 검산한다. `run_01/index.html`을 브라우저로 열면 사진별로 세 방식을 바꿔 볼 수 있다. 5번 사진이 혼합 트레이 실패 사례다. 원본 이미지를 로컬 경로로 참조하며 원본·실험 출력은 Git에서 제외한다.

~~~powershell
..\.venv_dino_clip\Scripts\python.exe -B experiments/containment_trays_20261230/evaluate.py experiments/containment_trays_20261230/run_01
..\.venv_dino_clip\Scripts\python.exe -B experiments/containment_trays_20261230/archive.py
..\.venv_dino_clip\Scripts\python.exe -B -m unittest experiments.containment_trays_20261230.test_evaluate experiments.slimsam_tray_20261230.test_compare
~~~

재추론할 때는 새 폴더를 지정한다. 모델이 로컬에 있어야 하며 CPU에서 수 분 이상 걸릴 수 있다.

~~~powershell
..\.venv_dino_clip\Scripts\python.exe -B experiments/containment_trays_20261230/infer.py experiments/containment_trays_20261230/replay
..\.venv_dino_clip\Scripts\python.exe -B experiments/containment_trays_20261230/evaluate.py experiments/containment_trays_20261230/replay --save
..\.venv_dino_clip\Scripts\python.exe -B experiments/containment_trays_20261230/render.py experiments/containment_trays_20261230/replay
~~~

저장 자료 12장의 포함 관계와 집계를 독립 검산했다. 테스트 11개가 통과했다. 네트워크를 차단한 Chrome에서 1366·390·320px 폭으로 사진 12장의 세 모드, 박스 수와 가로 넘침을 확인했고 데스크톱에서 정답 표시도 확인했다.
