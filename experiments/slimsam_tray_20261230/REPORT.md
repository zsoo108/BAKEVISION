# 붙은 빵의 중복 탐지에서 SlimSAM이 도움이 됐나?

2026-12-30 · 공개 실사 1장 · CPU 실험 · 운영 POS에는 미적용

**박스에 포함 비율 규칙만 적용해도 SlimSAM과 같은 후보 4개가 남았다.** 두 방식 모두 크루아상 3개를 찾았지만 위쪽의 품목 미확인 페이스트리도 크루아상으로 분류했다. 그대로 합산하면 크루아상 4개다. 이 사례에서 SlimSAM을 추가할 근거는 부족하다.

![중복 제거 후 사각형과 마스크 비교](../../docs/portfolio_media/08_slimsam.png)

사진 [Andrew Malone](https://www.flickr.com/photos/andrewmalone/5408824268) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · 예측 박스와 마스크 추가. Open Images 사진 `27111a7799d70394`의 크루아상 3개에는 정답 박스가 있고 다른 페이스트리 1개는 품목이 불명확하다.

## 측정 결과

| 방식 | 전체 후보 | 크루아상 원출력 | 평가 범위 크루아상 | 위치·품목 일치 | 평가 범위 오탐 |
|---|---:|---:|---:|---:|---:|
| 기본 DINO + CLIP (기존 기록) | 5 | 2 | 2 | 2/3 | 1 |
| 기본 + SlimSAM (기존 기록) | 5 | 5 | 3 | 2/3 | 1 |
| 완화 DINO + CLIP | 9 | 5 | 4 | 3/3 | 3 |
| 완화 + SlimSAM | 9 | 8 | 5 | 3/3 | 3 |
| 완화 + 박스 포함 비율 90% | 4 | 4 | 3 | 3/3 | 0 |
| 완화 + SlimSAM + 마스크 포함 비율 90% | 4 | 4 | 3 | 3/3 | 0 |

원출력은 모델이 크루아상으로 분류한 전체 수다. 사용자가 검수하거나 승인하기 전의 값이다. 평가할 때만 미확인 페이스트리 영역을 제외했다. 오탐에는 평가 범위에서 정답과 일대일로 대응하지 못한 모든 품목의 후보가 포함된다. [기존 채점 코드](../yolo26_real_comparison/compare_real.py)를 그대로 사용해 병합 박스를 정탐에서 제외하고, 박스 IoU 0.5 이상과 품목 일치를 요구했다. 마스크의 외접 사각형을 채점했다. 픽셀 단위 정답이 없어 윤곽 정확도는 측정하지 않았다.

## 왜 결과가 달라졌나

1. [기존 SlimSAM 실험](../dino_sam_croissant_20261125/README.md)에서 기본 DINO가 놓친 가운데 빵을 복구하기 위해 [완화 설정](../dino_clip_stage_audit_20261126/REPORT.md)을 적용했다. DINO 점수 0.15, 면적 상한 30%, NMS IoU 0.55로 기존 9개 후보의 좌표와 품목이 재현됐다. SlimSAM으로 박스별 마스크 3개씩 27개를 만들고 256픽셀 이상, 박스 내부 비율 65% 이상 중 모델 추정 점수가 가장 높은 마스크를 하나씩 선택했다. 20종 CLIP으로 배경을 가린 후보를 다시 분류했다. 가장 많이 겹친 마스크의 IoU도 0.783으로 기존 중복 제거 기준 0.80에 못 미쳤다. 9개가 모두 남아 오탐이 줄지 않았다.
2. 가운데 빵의 부분 후보 7과 전체 후보 17은 마스크 IoU가 0.479였지만 작은 마스크의 99.93%가 큰 마스크 안에 있었다. 이 관찰을 바탕으로 면적이 큰 후보부터 남기고, 이미 남은 후보와의 교집합이 작은 후보 면적의 90% 이상이면 작은 쪽을 제외했다. 원래 박스에도 같은 규칙을 적용해 대조했다. 양쪽 모두 7·25는 17에, 35는 4에, 3·33은 1에 포함돼 제외됐다. 최종 후보는 1·4·15·17이며 1이 채점에서 제외된 위쪽 페이스트리다.

후보 생성·중복 제거에는 정답을 입력하지 않았다. 같은 사진에서 문제를 관찰하고 규칙을 정한 뒤 다시 평가했으므로 독립 성능은 미검증이다. 작은 빵이 큰 빵 위에 놓이면 실제 상품도 사라질 수 있다. **다음 검증은 다른 사진에서 90%를 고정하고 실제 작은 빵의 누락과 중복 감소를 함께 세는 것**이다. 검증 전에는 직원 확인 절차를 유지한다.

## 시간과 재현

CPU 4스레드 단일 실행에서 완화 DINO + CLIP은 37.67초, SlimSAM은 14.06초, 마스크 기반 CLIP 재분류와 기존 중복 제거는 1.12초였다. 합계 52.85초로 추가 비용은 약 15.18초였다. 모델 로딩과 파일 저장을 제외했다. 별도 포함 비율 계산은 박스 약 0.16ms, 마스크 약 7.84ms였다. 평균 속도는 측정하지 않았다.

Windows PowerShell의 `AI_Bakery_POS`에서 실행한다. Python 3.12.10, torch 2.8.0+cpu, torchvision 0.23.0+cpu, transformers 4.50.0, NumPy 2.5.4, Pillow 13.0.0을 사용했다. Transformers가 기존 느린 이미지 전처리기와 `box_threshold` 변경 예정 경고를 출력했으나 현재 버전으로 추론이 완료됐다.

- 기존 로컬 자료는 `experiments/bplusplus_public_eval/evaluation_manifest.json`, 같은 폴더의 `originals/27111a7799d70394.jpg`, `models/dino-clip/{dino,clip}`, `experiments/dino_sam_croissant_20261125/checkpoints/slimsam-50-uniform`이다. [기존 실험 설정](../dino_sam_croissant_20261125/settings.json), [저장된 비교 입력](../dino_luna_20261230/sample.json)과 사진·모델 해시를 확인한다.
- `run_01`은 이번 결과다. 아래 명령은 저장한 마스크 9개와 결과를 읽어 다시 채점한다. 모델 실행이나 다운로드는 없다.

~~~powershell
..\.venv_dino_clip\Scripts\python.exe -B experiments/slimsam_tray_20261230/compare.py experiments/slimsam_tray_20261230/run_01
..\.venv_dino_clip\Scripts\python.exe -B -m unittest experiments.slimsam_tray_20261230.test_compare
~~~

새로 추론할 때는 기존 파일을 덮어쓰지 않도록 비어 있는 새 경로를 쓴다. 아래 예시는 새 폴더 `replay`를 만든다.

~~~powershell
..\.venv_dino_clip\Scripts\python.exe -B experiments/slimsam_tray_20261230/run.py --output experiments/slimsam_tray_20261230/replay
..\.venv_dino_clip\Scripts\python.exe -B experiments/slimsam_tray_20261230/compare.py experiments/slimsam_tray_20261230/replay --save --html
~~~

결과 폴더에 `results.json`, 선택한 마스크 PNG 9개, `comparison.json`, `comparison.html`을 저장한다. HTML은 이 사진을 위한 오프라인 해설 화면이다. 원본과 가중치, 생성된 결과 폴더는 Git 제외 대상이다.

저장된 9개 마스크의 해시·해상도·면적·박스와 제거된 후보 목록을 독립 검산했다. 선택되지 않은 18개 마스크는 보관하지 않았다. 단위 및 재생 테스트 4개가 통과했고, 오프라인 Chrome에서 폭 1366·390·320px로 중복 제거 전후 수치와 정답 박스 표시를 확인했다.
