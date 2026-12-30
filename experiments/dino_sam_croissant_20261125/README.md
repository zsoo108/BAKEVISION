# BAKEVISION · DINO + SlimSAM + CLIP

개발용 실사 `27111a7799d70394` 1장을 기존 정답으로 평가했습니다. 크루아상 3개의 개별 위치는 IoU 0.5 이상에서 일대일로 대응합니다. 병합 박스는 정답 두 개 이상의 각각 50% 이상을 덮는 박스이며 개별 일치에서 제외합니다. 기존 제외 영역에 해당하는 예측은 오탐과 평가 수량에서 제외합니다. 원본 사진은 Andrew Malone, CC BY 2.0입니다. [출처](https://www.flickr.com/photos/andrewmalone/5408824268)

## 실행

프로젝트 루트 PowerShell에서 실행합니다. 기존 DINO·CLIP 모델과 Transformers 4.50.0이 설치된 `.venv_dino_clip`을 사용합니다. `checkpoints/slimsam-50-uniform`에는 `config.json`, `preprocessor_config.json`, `model.safetensors`가 필요합니다. 이번 실행에서 다운로드한 모델은 111,884,344바이트였고 SHA-256은 `c6146291d993f315ae1951e1209555d6c9dea1404546dc54edbc3f15fb1d8e69`입니다. [모델 배포 페이지](https://huggingface.co/nielsr/slimsam-50-uniform)

```powershell
..\.venv_dino_clip\Scripts\python.exe -B experiments/dino_sam_croissant_20261125/run_experiment.py --output experiments/dino_sam_croissant_20261125/run_next
```

새 출력 폴더를 지정합니다. 기존 DINO 후처리를 통과한 박스마다 SAM 마스크 3개를 생성합니다. 박스 내부 비율과 면적 조건을 통과한 마스크 중 모델의 예상 IoU가 가장 높은 것을 선택합니다. 선택한 마스크에서 바운딩 박스를 추출하고 마스크 바깥을 회색으로 채운 크롭으로 기존 20종 CLIP 분류를 수행합니다. 중복 억제는 마스크 IoU 0.80을 적용합니다. 정답 좌표와 개수는 평가에서만 읽습니다.

## 실행 결과

임계값 통과 DINO 박스 15개에서 기존 필터를 적용해 프롬프트 5개를 얻었습니다. SlimSAM은 마스크 15개를 생성했고 프롬프트당 한 개씩 총 5개를 선택했습니다. 마스크 중복 억제로 제거된 후보는 0개였습니다. 다섯 마스크 PNG의 원본 해상도와 바운딩 박스 좌표를 다시 대조했습니다.

| 방식 | 위치 일치 | 위치와 품목 일치 | 병합 | 미탐 | 평가 범위 오탐 | 크루아상 수량 오차 | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n 기존 저장값 | 0/3 | 0/3 | 1 | 3 | 1 | −2 | 113.8ms |
| DINO+CLIP 재실행 | 2/3 | 2/3 | 0 | 1 | 1 | −1 | 13.17초 |
| DINO+SlimSAM+CLIP | 2/3 | 2/3 | 0 | 1 | 1 | 0 | 20.92초 |

오탐에는 개별 일치하지 않은 병합 박스가 포함됩니다. SAM 적용 후 CLIP은 가운데 후보를 크루아상으로 바꿨지만 그 후보의 IoU는 0.4471에서 0.4743으로만 올라 개별 위치 기준에 미달했습니다. 평가 범위 안의 크루아상 예측은 3개지만 정확히 대응된 개체는 2개입니다. 또한 품목 미확인 페이스트리와 겹친 두 출력도 크루아상으로 분류해 실제 시스템이 그대로 세면 5개가 됩니다. 자동 마스크 탐색과 포인트 프롬프트는 실행하지 않았습니다.

CPU 4스레드를 사용했습니다. YOLO는 기존 실행의 3회 중앙값이며, DINO와 SAM은 이번 단일 측정값입니다. SAM 경로 시간에는 원래 DINO+CLIP 단계와 마스크 생성 7.29초, 마스크 재분류·중복 억제 0.46초가 포함됩니다. 로딩과 결과 파일 저장은 제외했습니다.

결과 파일은 `run_slimsam/results.json`, `run_slimsam/comparison.jpg`, `run_slimsam/mask_overlays.jpg`와 프롬프트별 마스크·오버레이입니다. 반복 사용된 개발 사진의 사례 결과이며 운영 배포 성능을 나타내지 않습니다.
