# Grounding DINO + CLIP 로컬 CPU 검증

일반 POS에서는 프로젝트 루트의 `start_bakevision.bat`를 실행합니다. FastAPI와 YOLO는 기존 `../.venv`에서 동작합니다. 사진 분석 API가 처음 호출되면 FastAPI가 `../.venv_dino_clip`의 추론 프로세스를 시작하고, 후속 요청에서 같은 모델을 재사용합니다. 기본 체크포인트는 `models/dino-clip/dino`, `models/dino-clip/clip`입니다. 체크포인트 다운로드는 별도 설치 절차에서만 이루어집니다. 실행 중인 기존 백엔드를 런처가 재사용할 경우, 코드 변경을 반영하려면 해당 백엔드를 재시작하세요.

프로젝트 루트에서 PowerShell로 실행합니다. `../.venv_dino_clip`은 기존 YOLO 환경과 분리된 Python 3.12 환경입니다. 아래 설치 및 다운로드는 사용자가 승인한 후 실행합니다. 모델 파일을 받을 수 있도록 PyTorch 인덱스, PyPI, Hugging Face에 접근 가능한 환경이 필요합니다.

```powershell
$dinoPython = '..\.venv_dino_clip\Scripts\python.exe'
& $dinoPython -m ensurepip
& $dinoPython -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
& $dinoPython -m pip install -r requirements-dino-clip.txt
& $dinoPython -m pip check
```

다음 명령은 필요한 가중치 형식 하나와 모델 설정·토크나이저만 다운로드합니다. 정확히 재현할 Colab 체크포인트 커밋이 있으면 각 호출에 `revision`으로 지정합니다.

```powershell
& $dinoPython -c "from huggingface_hub import snapshot_download; snapshot_download('IDEA-Research/grounding-dino-tiny', local_dir='models/dino-clip/dino', allow_patterns=['*.json','vocab.txt','model.safetensors']); snapshot_download('openai/clip-vit-base-patch32', local_dir='models/dino-clip/clip', allow_patterns=['*.json','merges.txt','pytorch_model.bin'])"
$env:BAKERY_DINO_CHECKPOINT = (Resolve-Path 'models/dino-clip/dino').Path
$env:BAKERY_CLIP_CHECKPOINT = (Resolve-Path 'models/dino-clip/clip').Path
& $dinoPython -m scripts.benchmark_dino_clip 'test_images/roboflow_tray_test.png' --output 'artifacts/dino_clip_local_run_01'
```

가중치 다운로드는 약 1.3 GB이며 패키지 설치 공간과 캐시를 포함한 작업 여유로 3~5 GB를 권장합니다. 패키지 실제 사용량은 환경과 캐시에 따라 달라지며 아직 측정하지 않았습니다.

`result.json`에는 모델 최초 로딩 시간, 첫 추론과 같은 프로세스에서의 반복 추론 시간, 각 실행 전후의 프로세스 RSS, 단계별 박스 수, 이미지 해상도와 SHA-256, 설정, Python·패키지 버전 및 탐지 결과가 저장됩니다. `--repeat`로 최초 실행 이후 반복 횟수를 조정할 수 있습니다. RSS는 시점별 측정치이며 최대 사용량과 다를 수 있습니다. `annotated.png`에는 박스 및 확인 필요 상태가 표시됩니다. SQLite는 상품 조회에만 읽기 전용으로 사용합니다.

이전 Colab 원본 예측과 수량을 비교하려면 위 예시 이미지 대신 정확히 같은 원본 사진을 입력하고, `--colab-json <원본-예측.json> --colab-image <Colab-원본-사진>`을 추가하세요. JSON은 `items[].predicted_class`와 선택적으로 `items[].confirmed_class`가 있는 기존 내보내기 형식을 사용합니다. 두 이미지의 SHA-256이 일치할 때만 비교하며, 원본 예측과 사용자 확인 수량을 별도로 기록합니다. Colab의 이미지 전처리와 모델 리비전까지 확인되기 전에는 결과 일치나 정확도를 보장할 수 없습니다.
