# BAKEVISION POS UI 및 최대 두 트레이 세션 (2026-11-16)

## 구현

- 사이드바 244px(중간 화면 224px), Lucide 공식 SVG 4개(22px / stroke 1.8), 메뉴 16px.
- 주요 안내 14~16px, 제목 30px. 좌우 카드 높이 일치, 합계·결제 하단 배치. 상세 탐지 목록은 접어서 이미지 공간 확보.
- 이미지와 SVG는 같은 영역에서 contain 비율로 표시. 원본 좌표, YOLO 추론, 클래스 및 가격 데이터 변경 없음.
- 상단 +는 window.open의 popup=yes,width=1440,height=960으로 별도 창을 요청한다. 브라우저가 탭으로 열 수 있으며 강제로 창을 보장하지 않는다.
- Web Locks 전역 gate가 동시 등록·예약을 직렬화하고 slot/reserve 잠금의 서로 다른 세션 ID를 최대 두 개 허용한다. 신규 창 로드 전에 예약하여 연속 클릭 경쟁도 제한한다.
- 열린 창은 브라우저가 잠금을 보유하고 종료·충돌·재시작 때 자동 해제한다. localStorage에 활성 창 수를 저장하지 않는다. 약 0.75초마다 새 상태를 반영한다.
- 제한 범위는 **같은 origin의 같은 브라우저 프로필**이다. 다른 브라우저·프로필·localhost/127.0.0.1 주소 간 전역 제한은 서버 변경 없이 보장할 수 없다.
- 직접 세 번째 탭을 열어도 POS 사용을 차단한다. 브라우저 창 자체를 강제로 닫지는 않는다. 동일 세션을 복제한 탭도 동시 사용하지 않는다.
- Web Locks 미지원 환경은 안전하게 POS 사용을 차단한다. 최신 Chrome/Edge의 localhost 환경을 권장한다.
- 장바구니·분석 이미지·확정 여부는 세션별 sessionStorage에 저장하여 페이지 이동·새로고침에 복원한다. 큰 이미지가 저장 한도를 넘으면 안내하고 장바구니 저장을 우선한다. 브라우저 종료 후 복원 여부는 브라우저의 세션 복원 정책에 달려 있다.
- 결제 pending 키도 세션별로 분리한다. 기존 미확정 결제 키는 첫 창에서만 이전하며, 기존 idempotency_key를 유지한다. 기존 서버 가격 검증·트랜잭션·중복 방지는 변경하지 않았다.
- +는 원래 창을 초기화하지 않는다. 별도 '현재 트레이 초기화' 버튼만 해당 창을 초기화한다.

## 실제 브라우저 검사

| 검사 | 결과 |
|---|---|
| 1440px 사이드바·아이콘·좌우 카드 높이 | DOM 검사 통과; 가로 넘침 없음 |
| 768px 세로 배치 | DOM 검사 통과; 가로 넘침 없음 |
| 라이트/다크 전환, 새로고침, 페이지 이동 | 통과 |
| 실제 test_bread.jpg 업로드·추론 | 기존 4개 탐지 표시 |
| 이미지/SVG 원본 크기 및 영역 | 원본 1000×1000, 동일 viewBox 및 렌더 영역 확인 |
| +로 두 번째 세션 생성 | 통과; 테스트 IAB는 별도 탭으로 열림 |
| 두 세션 시 + 비활성화·안내 | 통과 |
| 직접 연 세 번째 세션 | POS 사용 차단 확인 |
| 둘째 종료 후 +로 재생성 | 통과 |
| 장바구니 독립성 | 첫 창 베이글 1개 2,800원, 둘째 크루아상 2개 7,000원 |
| 둘째 초기화 | 첫 창 2,800원 유지 |
| 새로고침 | 둘째 수량 복원, 새 둘째 창 분석 이미지 복원 확인 |
| 이미지 독립성 | 둘째 이미지 1개 / 첫 창 이미지 0개 유지 |
| 콘솔 | 첫 창 오류 없음; 팝업 IAB에 Electron sandbox 초기화 오류 2건 관측, POS UI·API는 동작 |

일반 브라우저의 독립 OS 창 표시, 전체 데스크톱 스크린샷 시각 검수, 실제 브라우저 전체 재시작, 실제 팝업 권한 차단 조작, 실카메라, 실제 결제 제출은 미검증이다. IAB 전체 페이지 스크린샷은 캡처 실패하여 데스크톱은 DOM 치수로 검사했다. 좁은 화면 다크 스크린샷은 dark-narrow.jpg에 있다.

## 자동 검사

- React production build 성공. 기존 React Router use client 및 500kB 번들 크기 경고는 남아 있다.
- 기존 cart.test.js 1개 통과.
- 새 trayWindows.test.js 4개 통과: 동시 세 번째 차단/종료 복구, 팝업 차단 후 예약 해제, 연속 열기 예약, 중복 ID·재시작 모의 검사.
- 기존 backend.tests.test_store 5개 통과. 임시 DB만 사용하며 동시 재시도 한 주문 저장·가격·집계·스냅샷 검증을 포함한다.
- 브라우저 검증 서버도 기존 테스트 DB 설정을 사용했으며 테스트 결제 POST는 수행하지 않았다.
- 기존 backend/models/data/tools/bread_review 파일의 SHA-256 비교 결과는 preservation_result.json에 기록한다.

## 실행

프로젝트 루트 AI_Bakery_POS에서:

```powershell
# 현재 Node는 있으나 npm 명령이 PATH에 없어 실제 검증에 사용한 명령
node frontend/node_modules/vite/bin/vite.js --host 127.0.0.1
# 운영 DB를 사용할 때는 BAKERY_DB_PATH 설정을 먼저 확인한다.
..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
node frontend/node_modules/vite/bin/vite.js build
node --test frontend/src/services/cart.test.js
node --experimental-vm-modules --test frontend/src/services/trayWindows.test.js
```

http://127.0.0.1:5173/ 에서 + 버튼 사용. POS 창을 같은 브라우저 프로필과 같은 주소로 열어야 동일 제한이 적용된다. 기존 5173 개발 서버를 재사용했으며 다른 서버로 교체하지 않았다.

## 수정 범위

frontend/src/App.jsx, main.jsx, style.css, pages/POS.jsx 수정.
components/SidebarIcon.jsx, components/icons/{4개 SVG, LICENSE}, components/TrayWindows.jsx, services/trayWindows.js, services/trayWindows.test.js 추가.
README에 이번 실행·동작 안내 링크를 추가했다. frontend/dist는 검증 빌드 산출물이다.
백엔드 코드·운영 DB·모델·데이터셋·검수 갤러리·사용자 라벨 및 검수 결과를 수정하지 않았다. Git 저장소가 감지되지 않았으며 init/commit/push/merge/브랜치 변경을 실행하지 않았다.
