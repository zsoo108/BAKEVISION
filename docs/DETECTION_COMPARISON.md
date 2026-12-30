# YOLO · 외부 이미지 분석 비교 (2026-11-17)

## 실제 제공기관과 구현 범위

처음 지정한 ETRI 객체검출은 공식 사이트 검색 색인의 **2025-06-30 운영 종료 공지**가 확인됐다. 공공데이터포털 소개는 남아 있으나 현행 서비스 사용 가능성을 증명하지 않는다. 개발가이드 직접 열기는 실패했다. 따라서 현재 유효한 요청 URL·인증 헤더·전송 크기·응답 명세·호출 한도를 공식 원문으로 재확인하지 못했으며, 종료된 과거 HTTP 엔드포인트에 키나 이미지를 전송하지 않는다. 과거 코드만 복사한 ETRI 어댑터는 만들지 않았다.

실제 파일은 프로젝트 내부 `.env`가 아니라 **상위 `미니개인프로젝트/.env`**였으며 `OPENAI_API_KEY`가 설정되어 있었다. 값은 출력·복사·수정하지 않았다. `.gitignore`의 `.env` 규칙도 확인했다. 공공데이터포털·ETRI·OpenAI 키는 서로 대체할 수 없다. 사용자가 제공기관을 **OpenAI 이미지 분석**으로 선택한 후 현재 키로 실제 호출을 진행했다.

제외 규칙의 범위는 `AI_Bakery_POS/.gitignore` 아래다. 상위 `.env`에는 이 규칙이 소급 적용되지 않으며 상위 `.gitignore`는 없었다. 현재 상위/프로젝트 경로 모두 Git 저장소가 아니어서 추적 상태를 Git으로 검증할 수 없었다. 해당 상위 파일을 다른 저장소로 관리할 경우 그 저장소에서도 제외해야 한다. 실제 키 문자열이 프런트 빌드 JS에 포함되지 않은 것도 로컬 비교로 확인했다(값 출력 없음).

새 `/dev/detection-compare` 화면은 POS와 별도 상태를 사용한다. 기존 모델·결제·장바구니를 교체하지 않으며 외부 결과를 상품 ID나 POS 품목으로 변환하지 않는다.

## 사용 방법과 API

기존 실행 방식 그대로 프로젝트 루트에서 백엔드를 시작한다.

```powershell
..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

다른 터미널에서 `frontend/`로 이동 후 `npm run dev`. 브라우저 `http://127.0.0.1:5173/dev/detection-compare` 또는 사이드바 **객체탐지 비교**를 선택한다. 기존 실행 프로세스는 새 백엔드 코드를 읽도록 재시작해야 한다.

1. JPG/PNG 한 장 업로드 또는 카메라에서 한 프레임 촬영.
2. 동의하지 않으면 **YOLO만 분석**. 업로드·카메라 영상 자체는 외부로 보내지 않는다.
3. **OpenAI 이미지 전송·API 비용 발생** 동의 후 비교 실행 시 한 장만 전송. 새 이미지를 고르면 동의는 해제된다.
4. 두 결과를 원본 이미지 픽셀 xyxy 좌표와 함께 표시. 외부 실패 시 로컬 성공 결과도 유지한다.

| API | 동작 |
|---|---|
| `GET /api/dev/detection-comparison/status` | ETRI 종료 상태, OpenAI 키 설정 여부·모델명. 키 값은 응답에 없음 |
| `POST /api/dev/detection-comparison` | multipart `file`, `confidence`(0.05~0.8), `external_consent`(기본 false) |

응답: `image`, `width`, `height`, `coordinate_format=original_pixels_xyxy`, `local`, `external`, `accuracy_evaluated=false`. 각 성공 결과는 객체 목록과 `elapsed_ms`를 포함한다. OpenAI 결과의 `result_type=actual_api_vision_estimate`, `confidence_kind=self_assessed_not_calibrated`로 표시한다. 외부 오류는 `detections=null`이며 0개 탐지로 표시하지 않는다. 전송 시도와 전송 확인이 불명확한 실패도 구분한다.

## 보안·요청 명세

- FastAPI가 환경변수 `OPENAI_API_KEY`를 우선 사용한다. 없으면 상위 `.env`, 프로젝트 `.env` 순서로 필요한 두 변수만 읽으며 프로젝트 설정이 우선이다. 자동으로 프런트 환경에 키를 넣지 않는다. `.env` 자체는 수정하지 않았다.
- `OPENAI_VISION_MODEL`은 선택 설정이며 기본 `gpt-4.1-mini`. 현행 이미지 입력·Responses·Structured Outputs 지원 문서를 확인하고 이 모델로 실호출 성공했다.
- HTTPS `POST https://api.openai.com/v1/responses`, `Authorization: Bearer` 인증. `input_image` 데이터 URL과 엄격 JSON Schema 사용. `store=false`, 출력 토큰 상한 2,000. 원문 인증 헤더·이미지·외부 오류 본문을 로깅하지 않는다.
- JPEG/PNG 최대 10MiB·2천만 픽셀. EXIF 보정 PNG가 좌표 기준이다. 외부 전송만 비율을 유지해 최대 1,280px JPEG로 축소한다. 정규화 0~1000 xyxy를 원본 픽셀로 복원한다. 왜곡·임의 클래스 ID 매핑 없음.
- 서버 단일 외부 요청 잠금, 최소 5초 간격. 연결 8초·읽기 등 40초 타임아웃. 인증·권한·한도/잔액·통신·형식 오류 처리, 자동 재시도 없음. 사업자 실제 호출 한도는 계정/모델 사용 등급에 따라 달라 고정 횟수로 주장하지 않는다.
- 최초 직접 연결은 실패했다. 실행 환경의 HTTPS 프록시를 반영한 뒤 정상 연결·실제 추론이 가능했다. 불필요한 SOCKS 의존성 설치 없이 기존 HTTPS 프록시를 사용했다. 신규 패키지는 설치하지 않았고 이미 설치된 python-dotenv를 requirements에 명시했다.

## 실제 호출 결과

아래는 첫 3건의 실제 API 결과다. 초기 모델 로드가 포함된 첫 YOLO 시간과 이후 시간을 같은 조건의 속도 벤치마크로 해석하면 안 된다. OpenAI 시간은 네트워크 왕복을 포함하며 브라우저 왕복은 제외한다.

| 입력 | YOLO | OpenAI | YOLO ms | OpenAI ms |
|---|---|---|---:|---:|
| 기존 테스트셋 단일 크루아상 | 크루아상 1 | croissant 1 | 6,710.22 | 10,345.35 |
| 실제 같은 빵 프레첼 2개 | 식빵 1, 이미지 전체에 가까운 박스 | pretzel 1, 두 개를 개별로 분리하지 못한 부정확한 위치 | 381.37 | 6,517.97 |
| 기존 `test_bread.jpg` 4종 합성 몽타주 | 크루아상·베이글·소금빵·소보로 4 | bread roll 2, croissant 1, pastry 1 | 410.03 | 9,199.17 |

3번째는 **이미 존재하던 합성 이미지**이며 이번에 생성하지 않았다. 실제 다종 트레이 검증을 대체하지 않는다. 브라우저에서도 같은 몽타주로 실제 OpenAI 1건을 추가 실행해 4개 응답 표시를 확인했다(10,545.07ms). 실제 이미지 분석 성공은 총 4건이다. 부정확한 박스·명칭 때문에 수량이 같다는 이유로 정확도가 같거나 우수하다고 주장하지 않는다. 정답 라벨 기반 정량 정확도 평가는 이번에 수행하지 않았다.

OpenAI는 고정 8/20개 빵 객체탐지 모델이 아니다. 이름과 위치를 언어모델이 추정하며 주관적 확신도는 YOLO의 탐지 신뢰도와 비교할 수 없다. 4종 이미지에서도 박스가 빵 일부만 감싸는 사례를 시각적으로 확인했다. **개발용 의미 분석·오류 사례 비교 가치는 있으나 정밀 수량 계산/결제용 YOLO 대체에는 부적합**하다.

## 실행 검증과 보존

- 백엔드 테스트 20개 통과: 실제 YOLO 추론, 별도 임시 DB 결제 멱등성·집계, 수요예측 회귀, 비교 API 입력/EXIF·좌표, 동의 없는 외부 호출 차단, 외부 인증·429·타임아웃·잘못된 응답 테스트. 외부 오류 테스트는 mock이며 실제 성공 4건과 구분한다.
- 프런트 단위 테스트 5개 통과, React 프로덕션 빌드 성공. 기존 번들 크기 및 의존성 경고는 남아 있다.
- 실제 Chrome 브라우저: 업로드만으로 전송 없음, 로컬만 분석, 동의 후 실응답 표시, 두 패널 원본 viewBox/비율 일치, 라이트/다크·새로고침 유지, 760px 폭 가로 넘침 없음, 페이지 이동, 두 트레이 수량 2/3 독립 복원, 테스트 결제 중복 클릭 요청 1건·이웃 트레이 유지. 페이지 오류 0.
- 카메라는 Chrome 가상 장치로 시작→한 프레임 촬영→스트림 정리/자동 추론 없음 확인. **실물 웹캠·권한 거부의 실제 사용자 장치 검증은 미완료.**
- 별도 브라우저 검사에서 권한 거부와 외부 한도 오류를 명시적인 모의 응답으로 주입해 업로드 대체 안내·로컬 결과 유지도 확인했다. 이 검사는 외부 실호출을 추가하지 않았다.
- 테스트 DB는 `.checks/etri_compare/` 아래 별도 파일만 사용했다. 실제 주문을 테스트로 추가하지 않았다.
- 보호 대상 1,269파일(best.pt 및 models 내부 파일, 기존 운영 DB, 가상 수요예측 자료, 사용자 reviews.json/작업공간 txt, POS·트레이 코드) 전후 SHA256 일치. 다른 모든 데이터셋을 전수 해시 검사했다고 주장하지 않는다. 원본 이미지·라벨 경로에 쓰는 코드는 추가하지 않았다.

주요 신규 파일: `backend/services/detection_compare.py`, `backend/services/openai_vision.py`, `backend/tests/test_detection_compare.py`, `frontend/src/pages/DetectionCompare.jsx`, `DetectionCompare.css`, 이 문서와 `artifacts/detection_compare_20261117/` 검증 자료.

수정 파일: `backend/main.py`(독립 API·외부 클라이언트), `backend/requirements.txt`(기설치 dotenv 명시), `frontend/src/App.jsx`(독립 메뉴·라우트), `README.md`(실행 안내 추가). 기존 POS·트레이·테마 컴포넌트, YOLO 서비스/가중치, 수요예측 모델 및 SQLite 스키마는 변경하지 않았다. Git 명령은 읽기 전용 상태 확인만 시도했으며 해당 경로는 저장소가 아니었다. init/commit/push/merge는 실행하지 않았다.

## 공식 참고 자료

- ETRI 종료 공지: https://aiopen.etri.re.kr/ (직접 요청은 타임아웃, 공식 페이지 검색 색인에서 종료 공지 확인)
- 공공데이터포털 ETRI 카탈로그: https://www.data.go.kr/data/15124654/openapi.do
- OpenAI 모델: https://developers.openai.com/api/docs/models/gpt-4.1-mini
- 이미지 입력 및 정밀 위치 추정 한계: https://developers.openai.com/api/docs/guides/images-vision
- 구조화 출력: https://developers.openai.com/api/docs/guides/structured-outputs
