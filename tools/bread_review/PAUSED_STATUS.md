# HTML 검수 갤러리 — 사용자 요청으로 일시 중단

기록일: 2026-11-16. 다종 트레이 데이터셋 실물 검수로 우선순위를 변경했다. 기존 작업을 삭제하거나 되돌리지 않았고 새 기능 개발·추가 브라우저 검증은 중단했다.

## 보존한 파일

- `tools/bread_review/index.html`, `style.css`, `app.js`: 53장 갤러리·필터·박스 편집·판정/메모 화면 코드
- `tools/bread_review/server.py`: 별도 로컬 검수 서버 및 JSON/이력/라벨 초안 저장 코드
- `tools/bread_review/seed_drafts.json`: 신규 3종 중 6장·8개 시작용 박스 초안(정답 아님)
- `data/bread20_review_workspace/catalog_snapshot.json`: 53장과 실제 잠정 후보 18장 카탈로그
- `data/bread20_review_workspace/evidence/`: 작업 전 보호 파일 해시와 별도 검토 미리보기
- `tools/bread_review/PAUSED_STATUS.json`: 중단 시점 코드 해시 및 상태

기존 v1/v2 이미지·라벨·검수 기록, POS React/FastAPI, 모델은 변경하지 않았다. 요청 문구의 후보 21장은 나열된 3+3+3+1+8 및 실제 기록과 달라 코드에는 실제 18장으로 표시한다.

## 실제 확인한 범위

기존 Python으로 서버 시작에 성공했고 JavaScript 구문 검사를 수행했다. 브라우저 초기 화면에서 전체 53장·후보 18장·사용자 판정 0건·학습 승인 0건, 이미지/박스/판정 UI 표시를 확인했다. 저장·복원이나 박스 편집까지 검증한 것은 아니다. 사용자 검수 결과 `reviews.json`은 아직 생성되지 않았고 `history/`는 빈 상태다.

미완료/미검증: 53장 전체 브라우저 로딩, 마우스 박스 생성·이동·크기 변경, 이미지 배율 정합성, 실제 디스크 저장·재시작 복원, JSON import/export, 서버 유효성/동시 저장 오류 테스트, 문서 마무리. 기능 코드는 작성했지만 사용 가능한 완성품으로 보고하지 않는다.

## 재개 방법

서버는 중단 시 종료했다. 이후 프로젝트 루트 PowerShell에서 다음으로 재개할 수 있다.

```powershell
cd D:\hjs\미니개인프로젝트\AI_Bakery_POS
..\.venv\Scripts\python.exe tools\bread_review\server.py --port 8765
```

브라우저: `http://127.0.0.1:8765/`. 종료: 실행 터미널에서 Ctrl+C. 재개 시 코드·워크스페이스 최신 상태를 먼저 확인하고 위 미검증 항목부터 수행한다. 학습 최종 승인과 YOLO 학습은 계속 금지다.
