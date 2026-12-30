# B++ 실사 자료 검토

## 확보 상태

신규 이미지 다운로드 0장, 신규 학습 승인 0장. 원본 요청에서 Freshly baked croissants는 HTTP 403, 아래 Commons 원본 3종은 HTTP 429를 받았다. Commons 페이지의 원본 파일 링크와 라이선스는 확인했다. 다운로드되지 않은 이미지의 실사 여부는 게시자의 촬영 설명에 근거한 후보 분류다.

| 후보 | 공개 수량 | 라벨과 용도 | 라이선스와 접근 상태 |
|---|---:|---|---|
| [Croissant, Korea Food Research Institute](https://universe.roboflow.com/korea-food-research-institute-mimsy/croissant-afzzn) | 288 | 인스턴스 분할, 크루아상 ID 1 후보. 마스크별 박스 변환 가능. 접촉 샘플 수와 실사 여부 미검증 | CC BY 4.0 표기, 내보내기 파일 미확보 |
| [bakery, bakeryresearch](https://universe.roboflow.com/bakeryresearch/bakery-hbr5t) | 5,222 | 객체 탐지. 일반 croissant만 ID 1 후보. bread_roll을 소금빵으로 변환 금지. chocolate croissant는 별도 검토 | CC BY 4.0 표기, 내보내기 파일 미확보 |
| [croissant v1.0](https://universe.roboflow.com/positives-workspace/croissant-v1-0) | 프로젝트 230, 버전 1은 166 표기 | croissant 및 tray 라벨. 개별 박스와 그룹 박스 검수 필요 | CC BY 4.0 표기, 내보내기 파일 미확보 |
| [bread, food](https://universe.roboflow.com/food-wjymc/bread-yqkvd) | 200 | 객체 탐지. croissant는 ID 1 후보, muffin의 초코 여부는 별도 확인 | CC BY 4.0 표기, 내보내기 파일 미확보 |
| [Freshly baked croissants](https://commons.wikimedia.org/wiki/File:Freshly_baked_croissants.jpg), Asimilovana | 1 | 크루아상 밀집 후보, 박스 없음 | CC BY-SA 4.0, 403 |
| [Stack of fresh delicious croissants](https://commons.wikimedia.org/wiki/File:Stack_of_fresh_delicious_croissants_(54412168419).jpg), AS Photography from Poland | 1 | 접촉·가림 후보. 잼 필링 제품으로 ID 1 적합성 확인 필요, 박스 없음 | CC BY 4.0, 429 |
| [소금빵](https://commons.wikimedia.org/wiki/File:소금빵.jpg), Jung Subin | 1 | 소금빵 ID 5 후보, 박스 없음 | CC BY-SA 4.0, 429 |
| [Schokoladenmuffins](https://commons.wikimedia.org/wiki/File:Schokoladenmuffins.JPG), 3268zauber | 1 | 미지원 품목 오탐 평가 후보, 박스 없음 | CC BY-SA 3.0 선택 가능, 429 |
| [Assortment of breads and pastries](https://commons.wikimedia.org/wiki/File:Assortment_of_breads_and_pastries.jpg) | 1 | 혼합 후보, 박스 없음 | 페이지의 공공저작물 출처 확인 안내에 따라 보류 |

Roboflow 숫자는 전체 공개 표기이며 목표 품목 수, 고유 원본 수, 실제 내보내기 성공 수와 다르다. [공식 SDK 절차](https://supervision.roboflow.com/0.31.3/how_to/process_datasets/)의 계정 기반 내보내기는 이번에 실행하지 않았다. 원본 단위 권리와 표시 의무도 반입 시 기록한다. CC BY는 출처·라이선스·변경 사항을 기록하고, CC BY-SA는 변형 자료를 배포할 때 적용되는 동일조건을 별도로 검토한다.

## 로컬 인벤토리

- 현행 실사 평가 작업공간은 0장이다. 기존 real_tray_workspace_v1에는 사용자 촬영으로 기록된 이미지 3장과 객체별 사용자 박스가 있다. 크루아상 1·소금빵 1·미지원 6이 있는 첫 트레이와 크루아상 3·초코머핀 6이 있는 둘째 트레이는 기존 개발 평가에서 사용했다.
- 세 번째 tray_01bbcbd7d07643b8는 225×225이며 소금빵(ID 5) 개별 박스 2개가 있다. 이용권 확인 체크는 있으나 재검수 미완료, 라벨 초안, training_approved=false이므로 반입하지 않았다.
- 기존 external_bread_research의 표본 검수 5건은 제외 4건, 보류 1건이었다. Roboflow breads-rlrso/bread-1azfu는 기존 데이터 출처이므로 신규 후보에서 제외했다.

## 반입 기준

실제 원본이 확보되면 SHA-256과 지각 해시를 사용해 기존 Train·Valid·Test 및 개발용 트레이와 대조한다. 촬영 세션과 유사 이미지 그룹을 함께 확인하고, 사진 1장에 동일 빵이 여러 개면 빵당 박스 1개를 검수한다. 기존 0~7 ID를 유지하고 미지원 물체는 평가용 정답에서 별도 품목으로 표시한다. 검수 및 중복 확인이 끝난 사진만 새 Train에 포함하고 독립 실사 평가 후보는 별도 세션으로 유지한다. 이번에는 신규 원본이 없어 교차 중복 검사를 실행할 대상과 학습 가능한 추가 데이터가 없었다.
