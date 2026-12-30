# 빵 20종 공개 데이터 조사

조사일: 2026-11-16. 공개 프로젝트 페이지·버전 페이지·공식 문서를 조회했다. **새 데이터 다운로드, 인증 API 호출, 라벨 파일 검수, 학습은 하지 않았다.** 아래의 전체 이미지 수는 해당 프로젝트/버전 표시값이며 목표 클래스별 확보량이 아니다. 사이트 내용은 이후 바뀔 수 있다.

## 출처별 확인 결과

모든 외부 후보의 클래스별 이미지 수·객체 수와 단일/실제 다종 트레이 비율은 **미확인**이다. 공개 클래스 이름만으로 목표 품목을 확보했다고 계산하지 않는다. `Object Detection` 표시는 박스 데이터 후보임을 뜻하며 실제 라벨의 완전성·타이트함·다운로드 가능성은 별도 검수가 필요하다.

| ID | 이름·원 출처 URL | 공개 수량·주요 클래스 | 라벨·라이선스 표시 | 대응·사용 판단 |
| --- | --- | --- | --- | --- |
| D01 | [bread / breads](https://universe.roboflow.com/breads-rlrso/bread-1azfu) | 프로젝트 1,687장; 기존 8종 | Object Detection / MIT | 로컬에 이미 보유. 원본과 bread_clean은 같은 데이터 계열이므로 합쳐 3,374장으로 세지 않는다. 로컬 라벨 기준 단일 객체 100%, 다중 객체 0%. 새 트레이 일반화 근거로 부족하다. |
| D02 | [Open Images V7 / Google](https://storage.googleapis.com/openimages/web/download_v7.html) | Bagel, Croissant, Muffin, Bread, Donut, Pretzel 등 boxable 클래스. 목표 품목별 수량은 조회하지 않음 | bbox CSV / 주석 CC BY 4.0, 이미지 CC BY 2.0 표기 및 개별 확인 요구 | Bagel/Croissant/Pretzel 후보. Muffin≠초코머핀, Bread≠식빵, Donut≠꽈배기/크림도넛. 광범위 클래스에서 직접 세부 라벨 매핑 금지. |
| D03 | [Bakery / FPT](https://universe.roboflow.com/fpt-zinsl/bakery-n7pqu) | 프로젝트 9,658장; croissant, croissant_chocolate, muffin, tart_egg 등 | Object Detection / Public Domain 표시 | 에그타르트·크루아상과 선별한 초코머핀 후보. croissant_chocolate를 뺑오쇼콜라로 자동 변환하면 안 된다. 프로젝트 표기만으로 제3자 원본 권리가 확인된 것은 아님. |
| D04 | [bread-detect / Ai Shop](https://universe.roboflow.com/ai-shop/bread-detect-n9xy9) | 764장; Maltese Bread, Packaged Bread, Pretzel | Object Detection / CC BY 4.0 | Pretzel 선별 후보. 포장 식빵을 기존 whitebread와 자동 통합하지 않는다. D05와 원본·파생 관계 미확인, 중복 위험 높게 관리. |
| D05 | [Bread-Detection / KieranProjects](https://universe.roboflow.com/kieranprojects/bread-detection-4p4u8) | 프로젝트 318장, 모델 연결 v4 764장; Pretzel 등 6클래스 | Object Detection / CC BY 4.0 | 프로젝트 수와 버전 수를 구분. D04와 수량·클래스 일부가 비슷하므로 독립 출처라고 가정하거나 합산하지 않음. |
| D06 | [My First Project / project](https://universe.roboflow.com/project-3kupg/my-first-project-iazyg) | 136장; melon bread, melonbread, coppe bread, objects, white bread | Object Detection / CC BY 4.0 | 멜론빵 후보. 두 melon 명칭의 의미와 objects 오라벨 확인 필요. white bread를 기존 포장 식빵과 자동 통합하지 않음. |
| D07 | [My First Project / pastryproducts](https://universe.roboflow.com/pastryproducts/my-first-project-rpyvu) | 100장; pain au chocolat, muffin, donut, Tart, 0, 1, objects | Object Detection / CC BY 4.0 | 뺑오쇼콜라 이름이 직접 존재. 클래스별 양은 불명. 숫자/objects 클래스와 누락 라벨을 재검수해야 함. |
| D08 | [Srifa Bakery](https://universe.roboflow.com/srifa/srifa-bakery) | 41장; sausage Bread, Chicken Sausage Bread, European Cheese 등 | Object Detection / CC BY 4.0 | 소시지빵 소량 후보. 기존 pizzabread와 시각 중첩 검토 필요. European Cheese를 치즈빵으로 해석할 근거 부족. |
| D09 | [bakery-detection2 / Shi](https://universe.roboflow.com/shi-jx53b/bakery-detection2-kusqs) | 38장; cinnamon roll, muffin, bread loave 등 | Object Detection / CC BY 4.0 | 시나몬롤 소량 후보. muffin은 초코 여부 미확인. 표본과 촬영 환경의 편향 확인 필요. |
| D10 | [food 101 dataset / Crystal](https://universe.roboflow.com/crystal-iemje/food-101-dataset-glubc) | 프로젝트 306장; 102클래스, garlic_bread 포함 | Object Detection 표시 / CC BY 4.0 | 마늘빵 약한 후보. Food101 계열 분류 사진이 전체 이미지 박스로 변환된 것인지, 실제 각 객체 박스인지 반드시 확인. 원본 계보·권리도 확인 전 채택 보류. |
| D11 | [Bread_Stage3 / First](https://universe.roboflow.com/first-efjvu/bread_stage3) | 현재 열린 페이지 1,380장·95클래스; egg_tart, muffin 등. 검색 색인의 1,158장·94클래스와 차이 있음 | Instance Segmentation / CC BY 4.0 | 열린 현재 페이지 수를 기록. 실제 인스턴스별 polygon이면 객체별 외접 bbox 변환 검토. 모든 빵을 하나의 mask/box로 합치면 안 됨. SKU 대응은 미확정. |
| D12 | [Dunkin' Inventory](https://universe.roboflow.com/inventory-ru79b/dunkin-inventory) | 검색 색인 748장·31클래스; Boston Kreme, Kreme Delight 등 | 검색 색인 Object Detection / CC BY 4.0 | 원 페이지 직접 열기는 실패. 크림도넛 약한 후보로만 기록. 브랜드 SKU와 한국형 크림도넛의 대응·실제 클래스/라이선스 재확인 전 사용 보류. |
| D13 | [My First Project / remi](https://universe.roboflow.com/remi-g5uw3/my-first-project-4zfyk) | 프로젝트 49장; twisted, glazed ring 등 | Object Detection / CC BY 4.0 | twisted가 한국 꽈배기인지 아직 모름. 선별 검토 후보이며 일반 Donut·French cruller를 꽈배기로 매핑하지 않음. |
| D14 | [home automation / project 1](https://universe.roboflow.com/project-1-0wyup/home-automation-2jeib) | 165클래스에 cheese bread 포함; 전체 이미지 수 미확인 | Object Detection / CC BY 4.0 | 빵 전용이 아니며 이름만 일치. 치즈빵의 형태·수량·박스·원본 계보 확인 전 낮은 우선순위. |

### 버전과 증강 확인 사례
[D03의 v2](https://universe.roboflow.com/fpt-zinsl/bakery-n7pqu/dataset/2)는 25,060장(train 23,103 / valid 985 / test 972), train 이미지당 출력 3개와 Mosaic 적용을 표시한다. 이는 독립 원본 25,060장 또는 실제 트레이 25,060장이 아니다. 원본 위주의 v1 또는 증강 전 자료를 우선 검토하고, 파생 이미지의 parent/scene 연결을 확보한 뒤 분할한다. 공개 valid/test도 우리 데이터와의 중복·장면 누수를 검증하기 전 독립 평가로 사용하지 않는다.

## API·다운로드·인증

Roboflow 후보(D01, D03~D14)는 공통적으로 **프로젝트/버전 권한 확인 → 소량 export → 검수 → 승인된 범위 확장** 순서다. 공식 SDK의 `project.version(version_number).download(model_format=..., location=...)`, export ZIP, CLI가 문서화되어 있다. 프로젝트별 버전 접근·계정 권한·실제 export는 이번에 인증 실행하지 않았다. 키는 환경변수/숨김 입력으로만 취급하고 코드·URL·로그·manifest에 저장하지 않는다. 새 자료는 원본 data 폴더 밖의 별도 sources 디렉터리에 둔다.

페이지의 “general detection API”와 Roboflow Instant 예시는 **데이터 export API가 아니며**, 해당 사용자 데이터로 학습된 모델 성능이나 실제 박스 품질을 증명하지 않는다. 현재 무료 여부·쿼터·비용도 확인하지 않았고 유료 호출을 하지 않았다.

D02는 Google 공식 bbox/이미지 메타데이터 파일과 공식 페이지가 안내하는 FiftyOne 클래스·샘플 제한 다운로드를 검토했다. 공개 자료 취득에 Roboflow 키가 필요한 것은 아니다. 전체 데이터 다운로드는 필요 없으며 이번에 실시하지 않았다. 이미지별 MID, 저자·원본 URL·라이선스·IsGroupOf/depiction/occlusion 등을 확인한다. Bread 상위 라벨과 Croissant 하위 라벨이 같은 물체에 중복되는 경우 단일 목표 라벨로 정리한다. `IsGroupOf` 한 박스를 개별 빵 수량 정답으로 사용하지 않는다.

## 라이선스·중복·트레이 적용 판단

- CC BY 4.0 표시 후보는 저자·출처·라이선스 링크·변경/변환 사실을 보존한다. 표시 라이선스가 원본 이미지의 권리를 보증하는 것은 아니므로 파생·재업로드 계보를 확인한다.
- D01의 MIT는 로컬 배포 설명과 공개 페이지 표시가 일치한다. 저작권·허가 고지를 새 배포물에도 유지한다. 로컬 다운로드 스크립트의 버전 4와 공개 사이트의 버전 목록은 실제 export 메타데이터로 대응시킬 필요가 있다.
- Public Domain 표시를 임의로 CC0라고 바꾸지 않는다. D03의 원본 권리 근거·다운로드 조건을 별도로 보존한다.
- D02의 [공식 설명](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)은 주석 CC BY 4.0, 이미지 CC BY 2.0 표기와 개별 라이선스 검증 필요성을 명시한다.
- 서로 다른 workspace 이름은 독립 출처의 증거가 아니다. 모든 후보를 기존 데이터와 함께 SHA-256·pHash·원본 URL·촬영 장면/영상 ID로 중복 검사한다. 검색/공개 수량을 합산하지 않는다.
- 모든 외부 후보의 실제 트레이 비율은 미확인이다. 큰 전체 수량이나 Mosaic 증강만으로 현장 적합성을 판단하지 않는다. 본 매장의 카메라·트레이·빛·배치로 만든 독립 테스트가 필요하다.
- 아몬드빵은 이번 조사에서 충분히 대응하는 박스 데이터셋을 확인하지 못했다. 마늘빵·치즈빵·꽈배기·크림도넛은 약한 후보만 있으므로 직접 촬영·SKU 확인·라벨링을 우선한다. ‘확인하지 못함’은 공개 데이터가 전혀 없다는 뜻이 아니다.

## 다음 소량 검수
클래스 정의 승인 후 우선 D03/D04/D06/D07/D08/D09를 대상으로 출처당 최대 20~30장 수준의 **제안된** 샘플 검수를 계획한다. 아직 받지 않았으며 대량 취득은 별도 승인 후 진행한다. 개별 객체 박스, 목표 품목, 누락 객체, 트레이 여부, 중복과 라이선스 근거를 기록한다. 증강/낮은 품질/모호한 SKU 자료는 확보량에서 제외한다.

## 공식 참고 문서
- [Roboflow 버전 export](https://docs.roboflow.com/datasets/versions/dataset-versions/exporting-data.md)
- [Open Images 다운로드·데이터 형식](https://storage.googleapis.com/openimages/web/download_v7.html)
- [Open Images 클래스·라이선스](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
- [CC BY 4.0 조건](https://creativecommons.org/licenses/by/4.0/)
- [Ultralytics Open Images 클래스 설정](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/open-images-v7.yaml)

위 링크는 조사 근거다. 라이선스 원문·데이터 버전·동의 근거를 보존할 실제 수집 manifest는 아직 비어 있다. 20종 데이터셋 준비 완료로 표시하지 않는다.
