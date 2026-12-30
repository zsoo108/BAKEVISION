# BAKEVISION — YOLO26n 실사 다중 트레이 학습 후보

## 범위

이 폴더는 이전에 검수한 키가 다른 다중 크루아상 실사 2장을 재사용한 학습 후보입니다. 학습이나 추론은 실행하지 않았습니다. 단일 크루아상 데이터와 독립 실사 평가셋은 이 구성에 포함하지 않았습니다.

| 이미지 | 원저작자 | 출처 | 사진 라이선스 | 개별 박스 | 부분 가림 | 화면 경계 잘림 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 9866833a9e7e4bc3.jpg | Kanko* | https://www.flickr.com/photos/kankan/169374802 | CC BY 2.0 | 3 | 2 | 2 |
| 1939a13eefa89971.jpg | Dennis Wong | https://www.flickr.com/photos/denniswong/3772652300 | CC BY 2.0 | 3 | 1 | 0 |

사진 라이선스 https://creativecommons.org/licenses/by/2.0/  
원천 후보 주석 Google Open Images, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/

학습 후보 사진은 프로젝트에 보존된 원본 바이트를 그대로 복사했습니다. 오버레이용 복사본에는 박스와 이름을 추가하고 표시 크기를 줄였습니다. COCO와 YOLO 박스는 기존 육안 검수본의 보이는 범위 기준 좌표입니다. 같은 촬영자·촬영 출처의 이미지는 같은 세션 그룹으로 관리합니다. 기존 데이터와의 해시 비교 범위 및 거리는 duplicate_check.json에서 확인할 수 있습니다. 해시 유사도는 다른 각도에서 촬영된 같은 세션까지 보장하지 않습니다.

## 파일

- images/train 및 labels/train — 학습 후보 이미지와 YOLO 박스
- annotations.coco.json — 동일 박스의 COCO 변환
- class_map.json — 기존 8개 클래스 ID
- review.csv 및 selection.json — 기존 수집 풀 21장의 채택·보류·제외 사유와 출처
- overlays — 채택 이미지의 박스 시각화
- acquisition_status.json — 새 원본 다운로드 결과

## 학습 판단

기존 실사 Train에만 별도로 병합할 수 있습니다. 기존 Valid·Test와 독립 실사 평가셋은 그대로 유지합니다. 목표 하한 30장까지 실사 다중 트레이 28장이 더 필요합니다. 현재 두 장 모두 크루아상 단일 품목 장면입니다. 소금빵과 크루아상 혼합, 지원·미지원 혼합 장면은 확보하지 못했습니다. 미지원 품목이 보이는 경우 별도 보류하고 처리 정책을 확정할 때까지 학습에 섞지 않습니다.

