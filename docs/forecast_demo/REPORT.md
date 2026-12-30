# BAKEVISION 2단계 — 가상 판매 데이터 수요예측 완료 보고

작성일: 2026-11-16. 이 작업은 실제 판매량·정확도를 주장하는 실매장 모델이 아니라 **가상 판매 데이터 기반 데모**입니다. 실제 두 회귀 모델을 학습하고 저장한 모델로 API·React 추론을 검증했습니다. 실제 판매 데이터 학습은 수행하지 않았습니다.

## 1. 기존 프로젝트 분석 및 보호

- 기존 React의 /forecast는 학습 전 안내 화면이었고 GET /api/forecast는 SQLite의 데이터 준비 상태를 반환했습니다. 기존 준비 상태 API는 그대로 유지하고 새 데모 API를 독립 추가했습니다.
- products.csv의 식별자는 product_id가 아니라 class_id 0~7입니다. DB의 products.id와 구분하기 위해 가상 CSV·예측 API는 기존 class_id와 상품명을 그대로 사용합니다.
- 기존 POSWorkspace/POS/트레이 저장 코드, App 헤더·사이드바·라우팅, 공통 CSS와 테마는 수정하지 않았습니다. 실제 주문 DB·스키마·YOLO 모델·이미지·라벨·53장 검수 결과를 학습에 사용하거나 변경하지 않았습니다.
- 보호 대상 8,446개 기존 파일의 SHA-256 비교에서 변경·누락 0개. 기존 개발 서버가 연결한 docs/ui-renewal/browser-test.sqlite3도 재시작 전후 해시가 동일합니다. 증거: preservation_result.json 및 browser-regression-proof.json.
- Git 저장소가 작업 시작 시 감지되지 않았습니다. init/commit/push/merge/브랜치 변경을 실행하지 않았고 사용자 변경을 되돌리지 않았습니다.

## 2. 환경 및 설치

Python 3.12.10. 기존 NumPy 2.5.4 / Pandas 3.1.1 / SciPy 1.18.1 / FastAPI 0.162.5 / Uvicorn 0.54.0을 유지했습니다.

미설치였던 LightGBM 4.7.0, XGBoost 3.4.1, scikit-learn 1.9.1, joblib 1.6.0 및 필요한 의존성 threadpoolctl 3.8.0, cloudpickle 3.1.2만 추가했습니다. 기존 패키지를 일괄 업데이트하지 않았습니다. 최초 pip는 관리 환경 Temp 권한 오류가 있어 프로젝트 내부 .tmp/forecast-pip로 임시 경로를 지정한 후 설치했습니다. 전체 실제 버전은 environment.json, 선택적 설치 목록은 backend/requirements-forecast.txt에 있습니다.

## 3. 가상 데이터

- 경로: data/forecast_demo/20261116_seed42_v1/sales.csv
- 날짜: **2026-07-20~2026-11-16**, 연속 120일.
- 8종 × 120일 = **960행**. date/class_id/product_name/quantity_sold.
- 상품 ID는 기존 class_id 그대로 0 베이글, 1 크루아상, 2 커스터드 크림빵, 3 피자빵, 4 단팥빵, 5 소금빵, 6 소보로빵, 7 식빵.
- NumPy Generator seed=42. 상품별 평균 24~55개 범위, 상품별 주말 배율 1.10~1.30, 하루 0.18%의 완만한 추세, ±1.5개 주간 변동 및 평균의 12% 표준편차 정규 잡음을 적용했습니다. 최종 판매량은 반올림한 0 이상 정수입니다.
- 모든 이름은 CSV에서 읽었습니다. 실판매 기록, 외부 데이터, 생성형 이미지/데이터 API는 사용하지 않았습니다.
- 누락값·중복 날짜/상품·음수/비정수·누락 날짜·상품명/ID 불일치를 검사하고 오류 시 중단합니다. 동일 환경/종료일/seed로 CSV 내용이 정확히 재생성됨을 자동 테스트했습니다.

## 4. 피처·시간 분할·누수 방지

피처 8개: class_id, 예측 대상일 day_of_week, is_weekend, lag_1, mean_7, mean_14, std_7, trend_recent.

모든 판매량 피처는 상품별 시간 정렬 후 **shift(1)** 한 이력으로 계산합니다. std_7은 ddof=0, trend_recent는 직전 7일 평균 − 그 이전 7일 평균입니다. 예측 대상일의 실제 판매량을 입력하지 않습니다.

| 구간 | 날짜 | 날짜 수 | 유효 학습/평가 행 |
|---|---|---:|---:|
| 이력 준비 | 2026-07-20~2026-08-02 | 14 | 학습 대상에서 제외 |
| 학습 | 2026-08-03~2026-10-17 | 76 | 608 |
| 검증 | 2026-10-18~2026-11-01 | 15 | 120 |
| 테스트 | 2026-11-02~2026-11-16 | 15 | 120 |

모든 상품이 같은 날짜 경계로 분리되며 무작위 분할을 하지 않습니다. 평가는 각 목표일 이전까지 관측한 실제 이력으로 다음 하루를 예측하는 one-step rolling 방식입니다. 예를 들어 11월 3일 예측에 이미 관측된 11월 2일 판매량을 lag로 사용할 수 있지만 그 이후 실제값은 사용하지 않습니다. 테스트 라벨로 모델을 다시 학습하지 않습니다.

현재/미래 판매량을 큰 값으로 바꿔도 해당 목표일 피처가 변하지 않는 검사와, 지정 기준일 이후 모든 행을 바꿔도 next-day 입력이 동일한 검사를 통과했습니다. 학습 가중치 자체의 미래 사용을 막기 위해 API의 명시적 기준일도 **학습 종료일 2026-10-17~데이터 마지막 날 2026-11-16**으로 제한합니다.

## 5. 학습·선정·평가

- Baseline: 직전 7일 관측 평균. 별도 학습 파라미터가 없는 실제 이력 기반 계산입니다.
- LightGBM: n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.06, min_child_samples=12, random_state=42, n_jobs=2, deterministic/force_col_wise.
- XGBoost: n_estimators=140, max_depth=3, learning_rate=0.06, reg:squarederror, hist, subsample=1, colsample_bytree=1, random_state=42, n_jobs=2.
- 각 회귀 모델을 학습 구간으로 한 번 학습했습니다. 검증 WAPE 우선(동률이면 MAE)으로 선정했고 selection_before_test.json을 먼저 저장한 뒤 테스트를 평가했습니다. 탐색/테스트 기반 튜닝·테스트 재학습·자동 재학습은 하지 않았습니다.
- 최종 선정 **LightGBM**. 검증 WAPE가 세 모델 중 가장 낮습니다. 모델은 train-only 가중치 그대로 저장했으며 최신 120일 이력은 추론 피처에만 사용합니다.
- MAE·RMSE 단위는 개, WAPE는 sum(abs(error))/sum(abs(actual))*100입니다. 분모 0이면 null(미산출)입니다. 음수 예측은 0으로 보정한 후 평가합니다.

| 모델 | 검증 MAE | 검증 RMSE | 검증 WAPE (%) | 테스트 MAE | 테스트 RMSE | 테스트 WAPE (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 5.167857 | 7.014041 | 11.236508 | 5.791667 | 7.431902 | 12.379765 |
| LightGBM (선정) | 3.599708 | 4.515152 | 7.826870 | 4.189733 | 5.291242 | 8.955610 |
| XGBoost | 3.641950 | 4.633372 | 7.918718 | 4.227331 | 5.325882 | 9.035977 |

상품별 지표는 artifacts/forecast_demo/20261116_seed42_v1/metrics_by_product.csv (3모델 × 2구간 × 8상품, 48행)에 있습니다. 전체 비교 CSV는 docs/forecast_demo/model_comparison.csv입니다. 평가 행별 예측은 evaluation_predictions.csv, 피처는 features_audit.csv에 저장했습니다.

selected.joblib 재로딩 전후 동일 입력의 예측은 배열 단위로 정확히 일치했으며 최대 절대 차이는 **0.0**입니다. 전체 모델·데이터 SHA-256과 버전은 manifest.json에 기록했습니다. 가상 데이터 성능으로 실제 매장 정확도를 보장할 수 없습니다. 90% 예측구간·Coverage·평균 구간 폭은 이번 단계에서 산출하지 않았습니다.

## 6. 내일 판매량 및 권장 생산량

기본 기준일 **2026-11-16**, 예측 대상일 **2026-11-17**. 시스템 날짜가 달라져도 기본값은 데이터 마지막 날의 다음 날이며 화면에 시스템 날짜와 두 날짜를 함께 표시합니다.

| class_id | 상품명 | 기준일 판매량 | 예상 판매량 | 권장 생산량 |
|---:|---|---:|---:|---:|
| 0 | 베이글 | 40 | 42.32 | 43 |
| 1 | 크루아상 | 56 | 59.32 | 60 |
| 2 | 커스터드 크림빵 | 37 | 37.38 | 38 |
| 3 | 피자빵 | 41 | 35.11 | 36 |
| 4 | 단팥빵 | 39 | 45.66 | 46 |
| 5 | 소금빵 | 62 | 62.63 | 63 |
| 6 | 소보로빵 | 53 | 47.95 | 48 |
| 7 | 식빵 | 31 | 28.22 | 29 |

전체 예상 판매량 **358.596253개**, 권장 생산량 **363개**입니다. 생산량은 상품별 `max(0, ceil(원본 예측값))`을 합한 값입니다. 음수는 0으로 보정하며 재고/이월 재고·안전 재고를 추가하지 않습니다. 표시값은 소수 둘째자리 반올림이므로 표시 행 합계와 원본 합계에 미세한 반올림 차이가 있을 수 있습니다.

실제 API 응답과 CSV는 next_day_predictions.json / next_day_predictions.csv에 있습니다. 예시로 기준일 2026-11-05를 지정하면 2026-11-06을 예측하는 것을 API와 브라우저에서 검증했습니다.

## 7. FastAPI 및 React 연동

새 API: `GET /api/forecast/demo?as_of=2026-11-05&class_id=0`.

- as_of 생략 시 마지막 관측일, class_id 생략 시 전체 8종. class_id=0도 정상 필터링합니다.
- 주요 응답: data_type=synthetic_demo, 모델명, 데이터 기간/행 수, as_of/target_date/system_date, 제품별 today_quantity/predicted_quantity/recommended_production, 전체 summary, 실제 저장된 validation/test 및 상품별 metrics.
- 상품 필터를 걸어도 KPI는 전체 8종 합계이며 화면에 명시했습니다.
- 모델·CSV·manifest를 최초 요청 때만 검증/로딩하고 재사용합니다. startup나 API 호출에서 fit/학습을 실행하지 않습니다. active.json 또는 BAKERY_FORECAST_DEMO_DIR로 산출물 경로를 지정하며 모델 교체 후에는 서버를 재시작합니다.
- 모델/파일 누락 503 forecast_model_missing, 잘못된 산출물 503 forecast_artifact_invalid, 추론 실패/비유한 값 503 forecast_inference_failed, 범위 밖 날짜 422, 미등록 클래스 404. 오류를 임의의 숫자로 대체하지 않습니다.
- 기존 GET /api/forecast의 실제 판매 데이터 준비 상태 응답과 POS 결제/분석 API는 보존했습니다.
- 기존 Forecast.jsx만 실제 모델 화면으로 바꾸고, Forecast.css는 .forecast-page 하위에만 적용했습니다. App/공통 CSS/헤더/사이드바/트레이/테마 코드는 동일합니다.
- 날짜 조회는 실제 form 값으로 요청하며 상품 필터 변경 중 사용자 날짜 입력을 덮어쓰지 않습니다. 이전 요청은 AbortController와 alive 검사로 정리합니다.

## 8. 실행한 검사

### 자동 검사: 18개 통과

- 새 수요예측 7개: 960행·ID·시드 재생성·누락/중복/음수 검사, lag/rolling 수동 대조와 누수 변조 검사, 기준일 이후 이력 제외, 공통 시간 경계·선정·재로딩, 음수/올림/비유한/WAPE 분모 0, 실제 API 날짜/필터/캐시/주문 미생성, 모델 누락 및 실패 오류.
- 기존 SQLite 저장/API 6개: 임시 DB 가격·트랜잭션·동시/동일 키 중복 방지·조회·집계.
- 기존 프론트엔드 cart/tray 5개: 두 트레이 상태·초기화·저장·복원·한도 및 기존 장바구니 기능.
- React production build 성공. 기존 Router use client 및 약 696kB 번들 크기 경고, 기존 Starlette httpx deprecation 경고는 남아 있습니다. 불필요한 패키지 업데이트로 경고를 없애지 않았습니다.

### 실제 브라우저

- :5173/forecast에서 기본 8상품, API와 같은 수치, 기준일/대상일/시스템 날짜, 실제 성능표 표시.
- 베이글 필터 및 2026-11-05 → 2026-11-06 조회 성공.
- 라이트/다크 시각 확인, 새로고침 후 테마 유지, 콘솔 error/warn 없음. 데스크톱 가로 넘침 없음.
- 별도 FastAPI :8002 / Vite :5175 및 **docs/forecast_demo/browser-regression.sqlite3**에서 실제 POS 회귀 검사. 크루아상 2개 7,000원과 소금빵 3개 8,400원의 독립 유지. 첫 트레이 결제 더블클릭에도 주문 1건/7,000원/수량 2개만 저장. 다른 트레이 8,400원 유지.
- 결제 후 별도 DB의 판매 내역 1건을 확인했습니다. 해당 주문을 추가해도 가상 예측 응답은 원본 서버와 **제품별 값까지 동일**했습니다. 실제 판매 기록과 학습 데이터가 섞이지 않습니다.
- 회귀 테스트 서버 :5175/:8002는 종료했습니다. 기본 개발 서버 :5173과 기존과 동일한 DB 설정으로 재시작한 :8000은 유지했습니다.
- 모델 데이터 파일·원본 이미지·라벨·검수 53장·기존 UI·기존 DB 파일의 보호 검사를 완료했습니다.

미검증: 실매장 데이터 성능, 실제 수요/품절 보정, 실제 웹캠의 영상 시작/재시작, 실제 매장 운영 배포. 작은 화면은 전용 CSS를 준비했지만 이번 브라우저 테스트에서 390px 뷰포트 적용을 확정하지 못해 모바일 시각 검증 완료로 표시하지 않습니다. 원본 YOLO 추론 성능 개선/재학습은 이번 작업 범위가 아닙니다.

## 9. 주요 생성·수정 파일

수정: backend/main.py (독립 GET API·서비스 상태 추가), frontend/src/pages/Forecast.jsx, README.md, PROJECT_PLAN.md.

추가:
- backend/services/forecast_features.py, forecast_demo.py, backend/requirements-forecast.txt
- backend/tests/test_forecast_demo.py, scripts/train_forecast_demo.py
- frontend/src/pages/Forecast.css
- data/forecast_demo/20261116_seed42_v1/sales.csv
- artifacts/forecast_demo/active.json 및 20261116_seed42_v1/ 아래 baseline.joblib, lightgbm.joblib, xgboost.joblib, selected.joblib, manifest.json, selection_before_test.json, metrics_by_product.csv, evaluation_predictions.csv, features_audit.csv, next_day_predictions.json
- docs/forecast_demo/의 본 보고서, 환경·보호·브라우저 결제 증거 JSON, 비교/예측 CSV·JSON, 화면 캡처 및 테스트 DB

## 10. 실행 및 재현

프로젝트 루트 D:\hjs\미니개인프로젝트\AI_Bakery_POS에서 PowerShell:

```powershell
# 산출물이 이미 있으므로 현재 화면 실행에 재학습은 필요하지 않습니다.
..\.venv\Scripts\python.exe -m pip install -r backend/requirements-forecast.txt
..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
node frontend/node_modules/vite/bin/vite.js frontend --host 127.0.0.1
# 실행 중인 기존 서버가 있으면 중복 시작하지 않습니다.
# BAKERY_DB_PATH는 기존 POS 환경에 맞게 유지하고 테스트 DB를 운영 데이터로 병합하지 않습니다.

# 별도 이름으로 재현: 기존 CSV·모델 경로는 덮어쓰지 않습니다.
..\.venv\Scripts\python.exe scripts/train_forecast_demo.py --end-date 2026-11-16 --seed 42 --run-id 20261116_seed42_v2
# 새 run으로 active.json이 바뀐 뒤 서버를 재시작해야 새 모델을 로드합니다.

node frontend/node_modules/vite/bin/vite.js build frontend
node --test frontend/src/services/cart.test.js frontend/src/services/trayStore.test.js
..\.venv\Scripts\python.exe -m unittest backend.tests.test_forecast_demo backend.tests.test_store backend.tests.test_api -v
```

현재 화면: http://127.0.0.1:5173/forecast
기본 API: http://127.0.0.1:8000/api/forecast/demo
서버 종료는 각 실행 터미널 Ctrl+C. 자동 학습/예약 작업은 없습니다.

## 11. 향후 실제 판매 기록 전환

1. 운영 DB는 읽기 전용 어댑터로 접근하고 paid_simulated 주문의 품목 수량을 서울 날짜·상품별로 집계합니다. order_items.product_id → products.id → products.class_id 매핑을 유지합니다. 실데이터를 이번 가상 CSV에 덮어쓰지 않습니다.
2. 휴무·미수집·품절·영업 관측 여부를 먼저 구분합니다. 관측되지 않은 조합을 일괄 판매량 0으로 채우지 않습니다. 현재 validate_sales는 누락된 일별 관측을 오류로 처리합니다.
3. 어댑터 출력은 동일한 date/class_id/product_name/quantity_sold 계약으로 만들고, 필요하면 영업일/품절 피처를 별도 버전으로 추가합니다. 검증·build_features·모델 평가·생산량 후처리는 재사용할 수 있습니다.
4. 충분한 실제 기간을 확보한 뒤 별도의 real 데이터/산출물 경로와 data_type, 날짜 경계, 기준선으로 다시 학습·평가합니다. 실제 데이터 전환 시 demo manifest의 데이터 유형/해시를 바꿔 끼우는 방식은 사용하지 않습니다. 현재 데모 서비스는 synthetic_demo만 허용합니다.
5. 새로운 모델은 독립 테스트 후 명시적으로 연결하고, 사용자 승인 없이 자동 학습/실데이터 덮어쓰기/운영 DB 수정은 하지 않습니다. 판매량을 실제 잠재 수요로 해석하지 않습니다.

## 참고한 공식 API 문서

- https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html
- https://xgboost.readthedocs.io/en/stable/python/python_api.html

![실제 모델의 제품별 추론 결과](forecast-products-dark.jpg)
