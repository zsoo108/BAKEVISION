# 공개 실사 독립 평가 후보

## 확보 및 사용 범위

[Open Images 공식 다운로드](https://storage.googleapis.com/openimages/web/download.html)의 Validation 박스·저작자 메타데이터와 공식 이미지 미러를 사용했다. 배포 JPEG 6장은 `originals/`에 바이트를 변경하지 않고 저장했다. 촬영 원본의 풀 해상도를 별도로 확보한 것은 아니다. `open_images_sources.json`에 이미지 주소, SHA-256, 크기, 정규화 박스 35개, Flickr 출처, 저작자 및 파일별 라이선스 메타데이터를 기록했다. 6장 모두 CC BY 2.0 표기다. 재사용 시 해당 파일의 저작자·출처·라이선스 및 주석 변경을 표시한다. `review.jpg`는 축소와 박스 표시를 적용한 검수 시트다.

| Open Images ID | 크기 | 원본 크루아상 개별 박스 | 검수 판정 |
|---|---|---:|---|
| 27111a7799d70394 | 1024×768 | 3 | 접촉·부분 가림 3개 위치와 수량 확인. 추가 페이스트리 1개의 SKU는 확정할 수 없어 평가 제외 영역으로 별도 표기 |
| 15a0f343cc9544a6 | 1024×766 | 4 | 그룹 박스 1개, 잘린 빵과 여러 변형 페이스트리 존재. 보류 |
| 179d5ecaf0fd2e9c | 768×1024 | 5 | 원본 박스 위치는 일치하나 베이컨을 포함한 변형으로 보임. 일반 크루아상 평가에서 제외 |
| 36dd21f5006a6b69 | 1024×577 | 5 | 크루아상 개별 위치 확인. 잘림과 미라벨 페이스트리 존재로 트레이 수량 검증 보류 |
| 3b06a06dff5a441b | 1024×768 | 3 | 일반형과 아몬드형 등 변형·미라벨 페이스트리 혼재. 보류 |
| b0c99dbc972660ec | 1024×768 | 5 | 프레임 경계에서 다수 잘림. 완전 수량 검증 보류 |

`evaluation_manifest.json`에 공개 실사 후보 한 장을 고정했다. 대상으로 확인한 크루아상만 클래스 ID 1로 변환했다. 별도 페이스트리는 수동 근사 박스로 표시한 미확정 품목이고, 지원 또는 미지원 SKU의 정답에는 포함하지 않는다. 용도는 크루아상 개별 위치와 수량만이며 전체 트레이 SKU 또는 자동 결제 검증에는 사용하지 않는다. 접촉·가림이 모두 확인된 채택 후보는 1장이다. 떨어져 있는 평범한 크루아상 3개 이상, 소금빵, 확인된 초코머핀, 품목 주석이 완전한 지원·미지원 혼합 트레이는 각각 0장이다. 모델 예측 없이 선정했다.

## 요청된 후보

SENTRY가 6장을 기존의 읽을 수 있는 이미지 파일 5,886개와 대조했다. 대상은 bread, bread_clean, RT-DETR 분할, 신규 단일 크루아상, bread20 표본, dense pilot, 실사 작업공간, 기존 연구 표본 및 Colab preflight다. 동일 SHA-256, 파일명 내 동일 Open Images ID, EXIF 보정 64비트 dHash 해밍 거리 5 이하가 각각 0건이었다. 신규 6장 사이 최소 거리는 21이다. 촬영 관계나 강한 크롭으로 인한 누수까지 배제할 수는 없다.

- [SUNSED Open Images](https://universe.roboflow.com/sunsed-qswxf/open-images-dataset-v6-foods-burqc/dataset/1) — CC BY 4.0 표기, Croissant와 Muffin 있음. Roboflow export는 미확보. 이번 JPEG는 별도로 확보한 공식 Open Images 원본 배포본이다.
- [BakeryV2](https://universe.roboflow.com/funkey/bakeryv2/dataset/1) — CC BY 4.0 표기. Almond_Croissant와 Tray가 일반 크루아상 또는 개별 객체를 보장하지 않는다. export 미확보.
- [ThreeSixteen](https://universe.roboflow.com/threesixteen-workspace/threesixteen-display-products/dataset/1) — MIT 표기, butter-croissant와 변형 클래스가 따로 있다. 버전 페이지의 증강 설정 때문에 원본 세션·중복·개별 저작권 확인이 필요하다. export 미확보.
- [HF Snacks Detection](https://huggingface.co/datasets/Matthijs/snacks-detection) — 다운로드 가능한 README를 HTTP 200으로 확인했다. 보유 CSV는 이미지 ID 및 정규화 박스 자료이며 기존 로컬 Train에 croissant 행이 없었다. muffin은 초코 품목을 보장하지 않는다. 기존 표본은 제외 4건·보류 1건으로 신규 편입하지 않았다.
- Wikimedia 공개 원본 별도 시도 6건은 HTTP 429 3건, 타임아웃 3건이다. 링크와 근거는 `nova/acquisition.md`에 있다.

Roboflow export가 필요하면 위 버전 페이지에서 로그인 후 Download → Download Dataset → Continue → COCO JSON → Download ZIP을 선택한다. 위 자료는 학습·추론을 실행하지 않고 검수했다.
