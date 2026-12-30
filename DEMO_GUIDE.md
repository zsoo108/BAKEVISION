# BAKEVISION 1.0 시연 가이드

**사진 업로드로 시작해 검수한 빵 3개를 장바구니에 확정하고, 모의 결제 뒤 판매 내역과 매출에 반영되는 흐름을 보여준다.**

## 시연 준비

- 준비된 프로젝트에서 `start_bakevision.bat`를 실행하고 POS 화면을 연다. 결제 시연은 별도 SQLite DB를 지정한 실행 환경을 사용한다. [실행 안내](README.md)
- 로컬 사진 분석에는 프로젝트 상위의 `.venv_dino_clip`과 `models/dino-clip/dino`, `models/dino-clip/clip`이 필요하다. 사진 분석 방식은 **정밀 인식**을 선택한다.
- [개발용 실사 사진](experiments/bplusplus_public_eval/originals/27111a7799d70394.jpg)을 준비한다. 시연에서 집계할 크루아상은 3개이며 사진 상단의 미확인 페이스트리는 품목이 확인되지 않아 집계에서 제외한다. 사진은 Andrew Malone, CC BY 2.0이다. [사진 출처](https://www.flickr.com/photos/andrewmalone/5408824268)
- 주문을 새로 저장할 경우 운영 서버가 사용하는 DB와 분리된 백엔드에 연결한다. 기존 주문 수를 먼저 확인해 시연 후 추가된 주문 1건을 찾을 수 있게 한다.

격리 DB로 직접 실행하려면 프로젝트 루트 PowerShell에서 다음과 같이 실행한다. 8182와 5192를 사용 중이면 빈 로컬 포트 두 개를 선택하고 백엔드 주소를 맞춘다.

```powershell
$env:BAKERY_DB_PATH = Join-Path $env:TEMP ('bakevision-demo-' + [guid]::NewGuid().ToString('N') + '.sqlite3')
..\.venv\Scripts\python.exe -B -m uvicorn backend.main:app --host 127.0.0.1 --port 8182
```

별도 PowerShell을 프로젝트 루트에서 열고 프런트엔드를 시작한다. 브라우저에서 `http://127.0.0.1:5192/`를 연다.

```powershell
Set-Location frontend
$env:BAKEVISION_BACKEND_URL = 'http://127.0.0.1:8182'
npm.cmd run dev -- --host 127.0.0.1 --port 5192
```

## 시연 순서

| 단계 | 화면과 조작 | 설명 |
| --- | --- | --- |
| 1 | **POS 계산**을 연다 | 인식·검수 영역과 확정 장바구니가 한 화면에 있다. |
| 2 | 여러 빵이 담긴 사진을 업로드한다 | 정밀 인식에는 기존 로컬 DINO+CLIP 경로를 사용한다. |
| 3 | **사진 분석 중…** 상태를 보여준다 | 검증 사진의 CPU 추론은 약 13.1초였다. 최초 모델 로딩과 브라우저 대기 시간은 환경에 따라 달라진다. |
| 4 | 번호가 있는 박스와 후보 목록을 보여준다 | Grounding DINO가 위치를 찾고 CLIP이 등록 20종에서 품목 후보를 고른다. |
| 5 | **확인 필요** 후보와 잘못된 품목·중복 박스를 검수한다 | 검증 사진에서는 크루아상으로 선택된 두 박스를 남기고 나머지 후보 세 개를 제외한 뒤, 빠진 크루아상 한 개를 수동 추가해 3개로 맞췄다. 품목 선택과 수량 수정도 가능하다. |
| 6 | 인식 결과 합계를 열고 **상품 확정**을 누른다 | 검수 합계와 장바구니의 크루아상 3개·10,500원이 일치한다. |
| 7 | 격리 환경에서 **모의 결제 확정**을 누른다 | 서버가 금액을 다시 계산한 뒤 주문을 저장한다. 브라우저 연속 클릭과 동일 요청 재전송에도 한 건만 저장되는 것을 검증했다. |
| 8 | **판매 내역**에서 방금 완료한 주문의 상세를 연다 | 품목·수량·결제액을 확인한다. |
| 9 | **매출 분석**을 열어 주문 시각이 포함된 기간을 선택한다 | 매출과 판매 수량의 증가를 확인한다. |
| 10 | **AI 수요예측**을 연다 | 완료 주문이 판매 이력에 반영되는 화면과 가상 데이터 기반 LightGBM 데모를 구분해 보여준다. 실제 판매 기반 예측은 데이터 부족 상태를 표시할 수 있다. |

## 실제 브라우저 캡처

| 화면 | 파일 |
| --- | --- |
| 사진 분석과 검수 후보 | [01_photo_review.png](docs/portfolio_media/01_photo_review.png) |
| 상품 확정과 장바구니 | [02_confirmed_cart.png](docs/portfolio_media/02_confirmed_cart.png) |
| 판매 내역과 주문 상세 | [03_sales.png](docs/portfolio_media/03_sales.png) |
| 매출 분석 | [04_analytics.png](docs/portfolio_media/04_analytics.png) |
| 수요예측 | [05_forecast.png](docs/portfolio_media/05_forecast.png) |

포트폴리오 정리 작업에서는 실제 Chrome에서 위 화면 다섯 장을 캡처했다. 판매·분석 화면에는 앞서 결제 검증에서 만든 주문이 들어 있는 격리 DB의 복사본을 사용했다. 캡처 전후 주문 수는 1건이었다. 이번에 새 결제를 저장하거나 테스트 스위트를 재실행하지 않았으며, 영상은 제작하지 않았다.

**발표 마무리 멘트**  
“빵을 인식하는 모델을 비교하고, 사용자가 실제 수량을 확인한 뒤 결제를 확정할 수 있도록 화면과 서버를 연결했습니다. 이 시연에서는 확인한 세 개의 크루아상이 주문 상세와 매출에 그대로 반영됩니다.”

