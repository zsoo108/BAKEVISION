# BAKEVISION 화면 내부 트레이 2개 — 완료 보고

작성일: 2026-11-16. 이전 별도 브라우저 창 생성 방식은 취소되었으며 이 문서가 현재 동작 기준입니다.

## 1. 변경한 파일

| 구분 | 파일 |
|---|---|
| 수정 | frontend/src/App.jsx, main.jsx, style.css |
| 수정 | frontend/src/pages/POS.jsx, components/SidebarIcon.jsx |
| 수정 | frontend/package.json (기존 npm test에 트레이 테스트 포함), README.md |
| 추가 | frontend/src/pages/POSWorkspace.jsx |
| 추가 | frontend/src/services/trayStore.js, trayStore.test.js |
| 실행 경로에서 제거 | frontend/src/components/TrayWindows.jsx, services/trayWindows.js, trayWindows.test.js |
| 이전 코드 보관 | docs/ui-renewal/tray-tabs/previous-window-code/*.txt |
| 검증 자료 | protected_before.json, preservation_result.json, payment-proof.json, payment-test.sqlite3, two-trays-dark.jpg |
| 선택적 테스트 설정 | docs/ui-renewal/tray-tabs/vite-test.config.mjs |

frontend/dist는 production build 산출물입니다. 기존 모델·원본 데이터·라벨·검수 기록·검수 갤러리·백엔드 소스·실제 판매 DB 및 스키마를 수정하지 않았습니다. Git 저장소가 감지되지 않았으며 init/commit/push/merge/브랜치 변경을 하지 않았습니다.

## 2. 헤더·사이드바·카드

- 검정 사각형 로고와 BAKEVISION / AI BAKERY POS 2단 워드마크. 날짜·시간과 테마 버튼 유지.
- 회백색 배경 위 둥근 카드형 사이드바. WORKSPACE / POS 계산 / 판매 내역 / 매출 분석 / 수요 예측의 실제 기존 라우트 유지.
- 기존 Lucide SVG를 재사용하고 Plus/X도 같은 viewBox·stroke 체계로 표시. 설정·도움말은 클릭되지 않는 '준비 중' 안내입니다.
- 데스크톱 카드 비율 약 60:40, 높이 520~620px 범위. 상·하단 경계 일치. 카드 내부 padding 및 버튼 간격 통일.
- 원본 분석 이미지와 SVG를 동일한 영역에서 contain 비율로 표시합니다. viewBox 및 원본 YOLO 좌표는 변경하지 않았습니다.
- 긴 장바구니 목록만 스크롤하며 합계·결제·수동 추가 영역은 고정합니다. 탐지 상세는 펼쳐서 확인합니다.
- 390px 화면은 세로 배치이며 탭과 버튼이 줄바꿈됩니다. 라이트·다크 색상 변수 및 localStorage 테마 저장 방식을 유지했습니다.

## 3. 트레이 탭 및 저장 구조

- 초기 트레이 1개. 제목 우측 초기화 옆 + 버튼으로 두 번째 트레이를 만들고 자동 선택합니다. 2개이면 +를 비활성화하며 사유를 표시합니다.
- X로 해당 트레이만 닫고 마지막 트레이 X는 비활성화합니다. 닫은 번호는 재사용하되 내부 ID는 새 UUID입니다.
- 미결제 장바구니가 있으면 닫기/초기화 확인 대화상자가 나타납니다. 취소는 변경하지 않으며 확정은 해당 트레이 초안만 제거합니다. 저장된 주문은 삭제하지 않습니다.
- 결제 결과가 미확정인 트레이는 동일 결제 키로 재시도하기 전까지 닫기/초기화를 막습니다. 결제 요청 처리 중에는 탭 이동/추가/닫기를 잠시 막습니다.
- React POSWorkspace는 최대 두 ID와 현재 탭을 관리합니다. sessionStorage의 bakevision.workspace.v2에 탭 목록·선택 탭을 저장합니다.
- 트레이별 cart / sourceImage / preview / confirmed / confidence / selected는 메모리 캐시와 bakevision.tray.<ID>.draft에 저장합니다. 금액은 탭 진입·장바구니 변경 때 기존 서버 quote API로 다시 검증합니다.
- 결제 재시도는 bakevision.tray.<ID>.pending으로 분리하고 기존 idempotency_key를 그대로 사용합니다. 기존 창의 세션 ID·draft·pending을 첫 트레이로 이전합니다. 기존 사용자 세션의 베이글 1개·2,800원 보존을 실제 화면에서 확인했습니다.
- 기존 URL tray 파라미터는 첫 이전에만 읽고 주소에서 제거합니다. window.open / BroadcastChannel / navigator.locks 및 창 수 동기화 코드는 frontend/src에 남아 있지 않습니다.
- sessionStorage 용량 초과 시 이미지는 메모리에 유지하고 장바구니 위주로 복구 자료를 저장하며 경고를 표시합니다. 새로고침 후 큰 이미지가 없을 수 있습니다. 브라우저 전체 종료 후 복원은 브라우저의 세션 복원 정책에 따릅니다.

## 4. 카메라·비동기 탐지

- 선택된 POS 컴포넌트만 마운트됩니다. 전환/닫기/초기화 때 이전 컴포넌트를 정리하여 모든 MediaStream 트랙 중지, AbortController 취소, generation 무효화를 수행합니다.
- FileReader와 getUserMedia의 지연 완료도 mounted/generation 검사 후 반영합니다. 이전 트레이 응답이 새 트레이 상태에 들어가지 않습니다.
- 이미지 업로드·카메라 중지는 기존 확정 장바구니를 변경하지 않습니다. 현재 트레이의 업로드 원본·탐지 결과·신뢰도를 따로 복원합니다.
- 실제 카메라 영상의 성공적인 권한 승인/스트림 시작/재시작은 검증하지 못했습니다. 버튼 호출·중지 및 전환 정리 경로를 검사했으나 실기기 검증이 남아 있습니다.

## 5. 실제 브라우저 결과

| 검사 | 실제 결과 |
|---|---|
| Chrome 전체 화면 시각 검수 | 새 로고·패널형 사이드바·줄어든 카드·결제 버튼 확인 |
| 1366×768 배치 | 카드 상단 230.4px / 하단 750.4px로 두 카드 일치, 결제 버튼 하단 670.3px |
| 390px 배치 | 가로 넘침 없음, 세로 카드·탭 줄바꿈 확인 |
| 두 트레이 추가 및 세 번째 제한 | 통과, 새 브라우저 창/탭을 앱에서 만들지 않음 |
| 수량·금액 독립 | 트레이 1 크루아상 2개 7,000원 / 트레이 2 소금빵 3개 8,400원 |
| 신뢰도 독립 | 트레이 1 0.10 / 트레이 2 기본 0.25 유지 |
| 닫기 취소·확정, 재추가 | 통과 |
| 초기화 취소·확정 | 통과, 다른 트레이 7,000원 유지 |
| 업로드·YOLO·확정 | test_bread.jpg 실제 추론 4개, 확정 11,100원 |
| 이미지·박스 비율 | 원본 1000×1000 / viewBox 0 0 1000 1000, 이미지·SVG 렌더 영역 일치 |
| 전환 중 탐지 | '분석 중'에 다른 트레이로 전환 후 다른 트레이 이미지 0개·빈 상태 유지 |
| 새로고침·라우트 이동 | 탭 2개, 업로드/탐지 결과·확정 장바구니 복원 |
| 긴 상품 목록 | 8개 시 목록 scrollHeight 716px / clientHeight 186px; 결제 버튼 화면 내 유지 |
| 상품 삭제 | 8개 23,500원 → 베이글 삭제 후 7개 20,700원 |
| 라이트·다크·새로고침 | 통과 |
| 판매 내역·매출 분석·수요 예측 이동 | 통과; 판매 없는 기본 DB 빈 상태와 별도 테스트 DB 판매 있는 차트 모두 확인 |
| 콘솔 | 최종 POS와 별도 결제 검증 페이지에서 error/warn 없음 |

브라우저 검증은 기본 5173 개발 서버를 재사용했습니다. 별도 테스트 DB 검증 이외에는 주문 POST를 수행하지 않았습니다. 검증용 브라우저 세션을 정리하고 기본 주소에는 빈 트레이 1개 상태의 새 검증 탭을 남겼습니다. 기존 사용자 Chrome 창의 자료를 테스트 주문으로 바꾸지 않았습니다.

## 6. 실제 모의 결제·SQLite 검증

실제 DB 보호를 위해 이번 작업에서 직접 지정한 **docs/ui-renewal/tray-tabs/payment-test.sqlite3**만 연결한 FastAPI :8002와 Vite :5175를 별도로 실행했습니다. 운영 서버 및 원래 Vite 설정은 변경하지 않았습니다.

- 트레이 1 크루아상 2개를 결제 버튼 더블클릭으로 모의 결제했습니다.
- API 로그상 주문 POST는 1회, 테스트 SQLite의 orders는 **1건**, 총금액 **7,000원**, order_items 수량 합계 **2개**였습니다. payment-proof.json에 읽기 전용 집계 결과를 저장했습니다.
- 트레이 2의 소금빵 3개·8,400원은 그대로 유지됐습니다.
- 결제된 트레이 1을 닫은 뒤에도 판매 목록은 1건이며 분석 화면은 매출 7,000원·판매량 2개·크루아상 TOP 1을 표시했습니다. 이는 테스트 DB 결과이며 실제 매출이 아닙니다.
- 테스트 서버 :5175 / :8002는 검증 후 종료했습니다. 테스트 DB는 증거 자료로 남기며 운영 데이터로 병합하지 않습니다.

## 7. 자동 테스트 및 한계

- production build 성공. 기존 React Router use client 무시 경고 및 약 693kB 번들 크기 경고는 남아 있습니다.
- 프론트엔드 5개 통과: 기존 장바구니 확정/수량 동작, 기존 ID 이전·재로딩·최대 2개, 닫기·마지막 탭 유지, 장바구니/이미지/신뢰도/pending 분리, quota 복구.
- 기존 backend.tests.test_store + test_api 6개 통과. 임시 DB로 동시 재시도 한 주문 저장, 동일 키 HTTP 재시도, 가격·트랜잭션·집계·조회 계약을 검사했습니다. Starlette TestClient의 기존 httpx deprecation 경고가 있습니다.
- 보호 대상 파일 8,432개의 SHA-256 비교에서 변경/누락 0개. 결과는 preservation_result.json에 있습니다.
- 남은 실기기 검증: 실제 웹캠 권한 허용·영상 시작·트레이 전환 후 카메라 재시작. 네트워크 장애 중 UI 결제 재시도, 브라우저 전체 재시작·저장소 차단은 수동 브라우저로 미검증입니다. 저장소 quota 처리는 자동 테스트로 검사했습니다.

## 실행 방법

AI_Bakery_POS 프로젝트 루트 PowerShell:

```powershell
# 기본 개발 서버 (기존 서버가 있으면 재사용)
node frontend/node_modules/vite/bin/vite.js --host 127.0.0.1
..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# 운영 DB를 사용할 때 BAKERY_DB_PATH가 테스트 DB로 지정되어 있지 않은지 먼저 확인
node frontend/node_modules/vite/bin/vite.js build
node --test frontend/src/services/cart.test.js frontend/src/services/trayStore.test.js
..\.venv\Scripts\python.exe -m unittest backend.tests.test_store backend.tests.test_api -v
```

http://127.0.0.1:5173/ 에서 현재 트레이 초기화 옆 + 사용. npm이 PATH에 설정된 환경에서는 frontend 폴더에서 npm run dev / npm run build / npm test도 사용할 수 있습니다. 이번 환경에서는 node 직접 명령을 실행했습니다.

검증용 트레이 2개·다크 화면:

![검증 세션의 두 트레이](two-trays-dark.jpg)
