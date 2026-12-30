# 20종 모델의 React + FastAPI 전환 영향 조사

2026-11-16. **변경 계획이며 이번에 애플리케이션 코드·DB·운영 CSV를 수정하지 않았다.** 현재 8종 모델을 유지한다.

| 파일/대상 | 확인한 현재 구현 | 20종 승인 후 필요한 변경 |
| --- | --- | --- |
| backend/services/detector.py | EXPECTED_NAMES가 8개 이름으로 고정. 모델 names와 불일치 시 503 | 버전 있는 모델/상품 클래스 manifest를 기준으로 검증하도록 수정. 20종 모델은 지금 경로만 교체하면 거절되므로 즉시 배포 금지. 기존 8종 manifest도 유지해 롤백 지원 |
| 모델 경로 | BAKERY_MODEL_PATH 환경변수 또는 models/best.pt. 프로세스당 캐시 | 검증된 새 이름의 가중치 절대경로를 지정하고 서버 재시작. 모델 해시·names·상품 매핑 일치 확인. 기존 best.pt 덮어쓰기 금지 |
| products.csv | class_id 0~7, 한국어명·가격 | 승인된 8~19와 실제 단가 추가. 이 준비 폴더 products_candidates.csv는 신규 가격 공란이며 운영 입력으로 쓰면 안 됨 |
| backend/database/store.py | products.id와 class_id 분리, CSV 최초 등록은 INSERT OR IGNORE | 기존 상품 PK와 주문 FK 유지. 승인된 신규 class_id만 새 상품 행으로 등록하는 명시적 migration/seed 계획 필요. OR IGNORE는 기존 이름/가격 수정 반영이 아니므로 검증 필요 |
| orders/order_items | 판매 당시 이름·단가·수량 스냅샷 | 기존 주문 금액 재계산/덮어쓰기/삭제 금지. 새 가격 적용은 신규 주문부터. 새 상품도 서버 금액 검증·멱등성·원자 저장 적용 |
| backend/main.py | /api/products, /api/detect, /api/quote, /api/orders 등 | 기본 응답 구조는 유지 가능. 새 ID가 일관되게 나오고 미등록 class 경고·수량 집계·오류 계약이 유지되는지 검증. 필요하면 model_version/class_manifest_version 메타데이터 추가 검토 |
| frontend/src/pages/POS.jsx | /api/products 기반 이름·가격 조회, 탐지 product_id와 장바구니 연결, 선택 목록 동적 구성 | 20종 목록은 대체로 데이터에 따라 표시 가능하나 메뉴 길이·동명이품·신규 가격·품절/미등록 정책·전체 20종 수동 추가를 실제로 검증. 신규 모델에서도 프레임이 장바구니 수정에 영향 주지 않게 유지 |
| frontend/src/services/cart.js | product_id와 quantity 기반 | ID를 class_id로 치환하지 않음. 20종 교차 구성·수량 변경·반복 확정 회귀 검증 |
| frontend 판매 내역/매출 분석 | API 데이터 기반 동적 표·차트 | TOP 5·20종 긴 이름·범례/막대/필터 표시, 기존/신규 주문 합계 일치·빈 상태 검증 |
| backend/tests/test_detector.py | range(8) 가짜 상품과 단순 id=class_id+1 시험 가정 | 신규 manifest의 별도 상품 PK 매핑으로 검증. 실제 운영에서 PK=class_id+1을 전제하지 않음. 8종 회귀/20종 시나리오 분리 |
| backend/tests/test_store.py | 8종 목록을 예상하는 검사 있음 | 기존 보호 검사는 유지하고 20종 migration·가격·역호환 테스트를 별도 추가 |
| scripts/audit_yolo.py | 기존 8종/기존 데이터 검사 중심 | model/data/class manifest 입력 기반으로 일반화할 후속 작업. 기존 감사 결과와 구분 |
| scripts/evaluate_trays.py | range(8)와 기존 products.csv 단가 사용 | 20종 class manifest와 확정 가격 snapshot을 입력받도록 수정한 후 도구 자체 검증 필요. 현재 상태로 20종 평가에 사용하지 않음 |
| app.py 및 기존 추론/학습 스크립트 | 기존 8종 참고 구현 | 보존. 이번 전환을 이유로 수정/삭제하지 않음 |

## 안전한 전환 순서
1. 기존 DB·가중치·클래스 manifest·상품표의 버전과 해시를 기록한다. 신규 가격 미확정 항목은 판매 활성화하지 않는다.
2. 20종 데이터·모델 평가와 기존 8종 회귀 검증을 끝내고 승인된 모델을 정한다. 클래스 후보가 탈락하면 20종 완료로 표현하지 말고 클래스 수·manifest·문서·평가를 다시 승인한다. 기존 ID 0~7을 이동하지 않는다.
3. 별도 검증 DB에 신규 상품 추가 migration을 적용한다. 기존 주문·PK·스냅샷을 보존하고 서버 계산·동일 키 재시도·집계를 검사한다.
4. detector의 검증 기준을 버전 있는 manifest로 확장하고 8종/20종 모델 양쪽을 검사한다. 모델만 먼저 갈아 끼워 운영 장애가 생기지 않게 모델+상품정보+설정의 묶음을 검증한다.
5. 실제 웹캠의 클래스별 탐지·신뢰도·박스·개수·지연, 상품 확정·수동 추가·수량·모의 결제·내역·차트를 통합 검증한다.
6. 승인 후 새 모델 경로로 재시작한다. 롤백 시 구 가중치/설정으로 되돌리되 신규 주문 기록을 삭제하거나 상품 행을 무작정 삭제하지 않는다. 롤백 모델이 자동 인식하지 못하는 신규 품목의 수동 처리 정책을 유지한다.

기존 8종 기능 보호와 20종 연동 완료는 별개의 검증이다. 현재는 영향 조사·계획만 완료했고 runtime은 변경하지 않았다.
