# 개발·검증 보고서

기준일: 2026-11-13. **소스 구현은 진행했지만 웹서비스 통합 실행 검증은 완료하지 못했다.** React/FastAPI 의존성 다운로드가 DNS 제한으로 실패했다. 모델 재학습은 하지 않았다.

## 기존 분석
- 프로젝트와 상위 폴더는 Git 저장소가 아니다. commit/push/merge/초기화 등 Git 변경 명령을 실행하지 않았다.
- 기존 README 전체를 읽고 데이터 수집·학습 개요, Streamlit 실행법, 원본 파일 설명을 유지하면서 현재 상태만 수정했다. 빈 파일로 취급하거나 새 README를 만들지 않았다.
- 기존 `app.py`는 이미지 업로드·YOLO 추론·CSV 가격·장바구니 수동 추가/삭제·수량 변경·전체 초기화를 지원한다. 실제 결제/DB 저장은 없다. 새 화면은 동일 역할을 나누어 구현하되 실시간 탐지와 장바구니를 명시적으로 분리했다.
- 기존 스크립트는 모듈 최상위에서 모델을 로드하고 일부는 추론 결과를 저장한다. API에서 그대로 import하면 부작용이 있어, 기존 Counter 기반 집계·CSV 가격 계산 방식을 새 서비스에 옮겼다. 원본 소스는 보존했다.
- 기존 `requriements.txt`, `train.py`, `predict.py`는 비어 있다. 원본을 고치지 않고 새 `backend/requirements.txt`를 추가했다.
- Python 3.12.10, Node 24.22.1. 기존 가상환경에는 FastAPI/Pydantic이 없다. npm은 PATH에서는 인식되지 않지만 `C:\Program Files\nodejs\node_modules\npm\bin\npm-cli.js`를 Node로 실행해 11.20.0을 확인했다. 런타임 pnpm 11.25.0도 확인했다.

## 매핑 대조
YOLO 모델 names와 `data/bread_clean/data.yaml`의 클래스 순서가 일치한다. 기존 CSV 첫 줄이 공백이어서 새 CSV 로더는 빈 줄을 건너뛰도록 했다. 원본 CSV는 수정하지 않았다.

| class_id | 모델 클래스 | CSV 상품 | 단가(원) | 새 DB 최초 상품 ID |
| --- | --- | --- | --- | --- |
| 0 | bagel | 베이글 | 2,800 | 1 |
| 1 | croissant | 크루아상 | 3,500 | 2 |
| 2 | custardcreambread | 커스터드 크림빵 | 2,500 | 3 |
| 3 | pizzabread | 피자빵 | 3,200 | 4 |
| 4 | redbeanbread | 단팥빵 | 2,200 | 5 |
| 5 | saltbread | 소금빵 | 2,800 | 6 |
| 6 | soboro | 소보로빵 | 2,000 | 7 |
| 7 | whitebread | 식빵 | 4,500 | 8 |

상품 ID와 class_id는 별도 필드다. API는 매핑을 조회하며 ID의 차이를 산술적으로 가정하지 않는다.

## 설계 문서
`PROJECT_PLAN.md`: 개요·문제·사용자·효과, 필수/후속/확장 기능, 단계별 흐름·흐름도, 4개 페이지·메뉴, 책임 분리, SQLite 테이블·스냅샷·멱등성, 요청/응답·오류 계약, YOLO/판매량 모델 분리, 데이터 누수 방지·평가·개발/검증 순서.

YOLO 개선을 필수 항목으로 추가했다. 별도 `YOLO_IMPROVEMENT.md`에는 실제 트레이 수집·출처/권한·라벨링·촬영 장면 분할·독립 평가·fine-tuning·모델 선택/롤백을 구체화했다. 설계 완료가 실제 학습/통합 완료를 의미하지 않는다.

## 신규 파일
- `PROJECT_PLAN.md`, `.gitignore`.
- `backend/__init__.py`, `backend/main.py`, `backend/requirements.txt`.
- `backend/database/__init__.py`, `backend/database/store.py`.
- `backend/services/__init__.py`, `backend/services/detector.py`.
- `backend/tests/test_store.py`, `test_detector.py`, `test_api.py`.
- `frontend/package.json`, `index.html`, `vite.config.js`.
- `frontend/src/main.jsx`, `App.jsx`, `style.css`.
- `frontend/src/components/Period.jsx`.
- `frontend/src/pages/POS.jsx`, `SalesHistory.jsx`, `Dashboard.jsx`, `Forecast.jsx`.
- `frontend/src/services/api.js`, `cart.js`, `cart.test.js`.
- `scripts/audit_yolo.py`, `scripts/evaluate_trays.py`.
- `docs/YOLO_IMPROVEMENT.md`, `tray_manifest_template.csv`, `yolo_audit.json`, 이 보고서.

설치 실패의 임시 캐시·로그와 Python bytecode는 사용자 기능 산출물이 아니며 .gitignore로 제외했다. 의존성 설치가 실패하여 프런트 lockfile은 생성하지 못했다. 운영 판매 DB나 가짜 판매 데이터는 생성하지 않았다.

## 수정한 기존 파일
- `README.md`: 소개·웹캠 핵심 흐름, 기술/구조/API·실행 안내·상태·검증 한계·YOLO 개선 계획을 필요한 절에서 갱신. 기존 수집/재분할/학습 이력·Streamlit 실행법·원본 파일 목록은 보존.
- 상위 `AGENTS.md`: README 빈 파일 기록, 예측 모델 미확정 문장, DB/프런트 미정 문장, 현재 상태의 단정만 최소 수정하고 웹캠 핵심·YOLO 개선 항목을 추가했다. 작업 규칙 전체를 재작성하지 않았다.
- `PROJECT_PLAN.md`는 이번 작업에서 새로 생성한 뒤 최신 웹캠·성능 개선 요청에 맞춰 갱신했다.

기존 Streamlit, 상품 CSV, 모델 가중치, 데이터셋, 학습 결과는 편집하거나 덮어쓰지 않았다. 기존 데이터의 train/valid labels.cache 수정 시각도 기존 날짜로 유지됨을 확인했다. 기존 test셋 전체 평가 시도는 원본 캐시 생성을 피하기 위해 시작 전 중단했으며 결과로 보고하지 않는다.

## 구현·검증 상태
| 항목 | 소스 상태 | 실제 검증 |
| --- | --- | --- |
| React 4페이지·라우팅·스타일 | 작성 | JS/JSX 10개 문법 오류 0; 빌드/브라우저 미검증 |
| FastAPI·입력/오류/API 계약 | 작성 | Python 문법 검사; 서버 시작·계약 테스트는 FastAPI 없음으로 실패 |
| 웹캠 시작/중지·권한 오류 | 작성 | 코드 확인만; 실제 장치·브라우저 미검증 |
| 프레임 요청 제어 | 작성 | 처리 중 다음 요청 생략, 세대 번호·abort·정리 코드 확인; 실환경 미검증 |
| YOLO 추론·박스·상품 매핑 | 작성 | 실제 test_bread.jpg 추론 및 서비스 테스트 통과; HTTP 미검증 |
| 상품 확정·수동 장바구니 | 작성 | 프레임 변경·반복 확정이 수량 누적/수동 편집에 영향 주지 않는 순수 로직 테스트 통과; 실제 클릭 미검증 |
| 서버 계산·모의 결제·SQLite | 작성 | 임시 SQLite 테스트 통과; 브라우저 결제 미검증 |
| 내역·기간·상세·분석 | 작성 | 서비스 집계/페이지/스냅샷 테스트 통과; 화면 연동 미검증 |
| 예측 페이지/API | 준비 상태 작성 | 실제 학습·예측 없음; 데이터 부족/준비 상태만 제공 |
| YOLO 개선 | 기존 모델·데이터 점검 및 도구/계획 준비 | 새 트레이 데이터·라벨·독립 테스트 없음; 추가 학습/전후 비교 미실행 |

### 통과한 검사
- 저장 서비스 unittest 5개: CSV 매핑·빈 상태, 서버 금액, 단가/상품명 스냅샷 구조, 동시 재시도 10회가 주문 1건만 생성, 키 충돌, 무효 수량·미등록/중복 상품·금액 불일치의 미저장, 매출·일별·시간대·상품 집계, 기간·페이지·재시작 유지.
- 탐지 서비스 unittest 1개: 실제 모델 이미지 추론·박스 범위·상품 매핑·수량·주석 이미지·손상 이미지 오류.
- 같은 탐지 서비스 테스트에서 기존 추론이 잠금을 점유한 경우 새 요청이 대기하지 않고 429를 반환함을 확인했다.
- Node test 1개: 프레임과 장바구니 분리·반복 확정·수량 범위.
- Python compileall 및 로컬 TypeScript transpileModule 기반 JS/JSX 문법 검사.

### 통과하지 못했거나 실행하지 못한 검사
- PyPI `fastapi` 설치: `pypi.org` DNS 해석 실패. 기존 패키지 일괄 업그레이드는 하지 않았다.
- pnpm 온라인 설치: registry 접속 실패. 오프라인 설치: Vite 메타데이터/캐시 없음.
- npm 설치: `registry.npmjs.org` ENOTFOUND. `npm run build`는 vite 미설치로 실패.
- FastAPI TestClient 테스트와 Uvicorn 시작: FastAPI 미설치로 실패. API가 정상 구동한다고 보고하지 않는다.
- 기존 Streamlit AppTest 시작 확인은 반환되지 않아 중단했으며 기존 앱 전체 동작을 재검증했다고 보고하지 않는다.
- 브라우저와 실제 카메라 권한/스트림/탐지/결제 테스트는 미실행. 실제 트레이 탐지 성능도 미검증.

## YOLO 점검 핵심
- YOLO11n, 8개 클래스, 2,606,584 파라미터, CUDA 사용 불가.
- clean 데이터: train 1,177 / valid 332 / test 178장. 모두 단일 객체 라벨. 잘못된 기본 라벨 형식은 이번 검사에서 없었다.
- split 간 동일 바이트 중복 0, 같은 클래스 pHash 거리≤4 교차쌍 0. 장면 ID·정답의 정확성은 자동 검사만으로 보장할 수 없다.
- `runs/`에 평가 CSV 없음. `best.pt` 내부 학습 당시 검증 지표 P 0.99741 / R 0.99861 / mAP50 0.995 / mAP50:95 0.98886을 확인했다. 독립 트레이 테스트 지표가 아니다.
- 체크포인트는 batch 8·device 0·Colab 데이터 경로이며 로컬 batch 4·CPU 기록과 계보가 다를 수 있다.
- 정답 없는 테스트 사진의 conf 0.1/0.25/0.5에서 각각 4개 탐지. 단일 스레드 CPU에서 예열 후 두 호출의 wall time은 약 0.104/0.107초였으나 반복 벤치마크·네트워크·웹캠 전체 속도는 아니다. 첫 호출은 모델 초기화 등으로 약 4.15초였다.
- 실제 트레이 실패 사진/정답이 없어 개별 미탐 원인·금액 오차를 확정할 수 없다. 데이터 구성상 도메인 차이·가림 등을 검증할 필요가 있다.

## 실행 방법과 다음 우선순위
README의 React/FastAPI 절차는 **의존성 설치가 가능한 환경에서 실행할 절차**다. 현재 성공한 실행 방법으로 표시하지 않았다.

1. 네트워크가 가능한 환경에서 README대로 누락 의존성을 설치하고 프런트 잠금 파일·빌드를 검증한다.
2. FastAPI API 테스트·서버 시작·React 통신을 확인한다. 임시 DB로 결제·재시도·집계 흐름을 점검한다.
3. 실제 웹캠으로 권한 거부·장치 없음·중지·지연 응답·트레이 교체·상품 확정·수동 수정·빈 판매 화면을 검증한다.
4. 독립 실제 트레이 테스트셋과 새 train/valid 정답을 준비한다. 검증셋에서 임계값 효과를 점검하고, 예상 학습시간 확인 후 사용자 승인 아래 fine-tuning한다.
5. 동일 독립 테스트에서 기존/개선 모델을 비교해 검증된 모델만 API에 연결한다.
6. 영업/관측/품절 상태가 확인된 판매 시계열이 확보되면 LightGBM·XGBoost와 기준선·예측구간을 학습·평가한다.

실제 PG·관리자 인증·취소/환불·재고·고성능 스트리밍은 이번 범위에서 구현하지 않았다.
