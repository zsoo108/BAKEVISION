
import hashlib
from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO
import io


# 1. 페이지 설정
st.set_page_config(
    page_title="AI Bakery POS",
    page_icon="🥐",
    layout="wide"
)


# 2. 모델 및 상품 정보
@st.cache_resource
def load_model():
    return YOLO("models/best.pt")


@st.cache_data
def load_products():
    return pd.read_csv("products.csv")


model = load_model()
products = load_products()

product_dict = products.set_index(
    "class_id"
).to_dict("index")

product_ids = sorted(product_dict.keys())


# 3. 세션 상태 초기화
if "image_hash" not in st.session_state:
    st.session_state.image_hash = None

if "cart_ids" not in st.session_state:
    st.session_state.cart_ids = []

if "detected_counts" not in st.session_state:
    st.session_state.detected_counts = {}

if "annotated_image" not in st.session_state:
    st.session_state.annotated_image = None


# 4. 장바구니 초기화 함수
def clear_cart():
    for class_id in product_ids:
        st.session_state.pop(f"qty_{class_id}", None)

    st.session_state.cart_ids = []


# 5. AI 인식 함수
def detect_bread(image, confidence):
    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    # 인식 결과 이미지 생성
    annotated = Image.fromarray(
        result.plot()[:, :, ::-1]
    )

    counts = Counter(
        int(box.cls[0])
        for box in result.boxes
    )

    return annotated, dict(counts)


# 6. 화면 제목
st.title("🥐 AI Bakery POS")
st.caption("AI 빵 이미지 인식 기반 자동 계산 시스템")

st.divider()


# 7. 이미지 업로드
uploaded_file = st.file_uploader(
    "빵 사진을 업로드하세요",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "AI 탐지 신뢰도",
    min_value=0.05,
    max_value=0.80,
    value=0.25,
    step=0.05
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # 8. 이미지가 변경되면 새로 인식
    new_image = (
        st.session_state.image_hash != current_hash
    )

    rerun_detection = st.button(
        "🔍 AI 다시 인식하기"
    )

    if new_image or rerun_detection:

        annotated, counts = detect_bread(
            image, confidence
        )

        st.session_state.annotated_image = annotated
        st.session_state.detected_counts = counts
        st.session_state.image_hash = current_hash

        clear_cart()

        for class_id, count in counts.items():
            if class_id in product_dict:
                st.session_state.cart_ids.append(
                    class_id
                )
                st.session_state[
                    f"qty_{class_id}"
                ] = count

    # 9. 화면 분할
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("AI 인식 결과")

        if st.session_state.annotated_image:
            st.image(
                st.session_state.annotated_image,
                use_container_width=True
            )

        detected_total = sum(
            st.session_state.detected_counts.values()
        )

        st.info(
            f"AI가 탐지한 빵: {detected_total}개"
        )

        st.caption(
            "인식되지 않은 빵은 장바구니에서 "
            "직접 추가할 수 있습니다."
        )

    with col2:
        st.subheader("장바구니")

        # 10. 수동 상품 추가
        available_ids = [
            class_id
            for class_id in product_ids
            if class_id not in st.session_state.cart_ids
        ]

        if available_ids:
            selected_id = st.selectbox(
                "상품 추가",
                options=available_ids,
                format_func=lambda cid:
                    product_dict[cid]["name"]
            )

            if st.button("➕ 상품 추가"):
                st.session_state.cart_ids.append(
                    selected_id
                )
                st.session_state[
                    f"qty_{selected_id}"
                ] = 1
                st.rerun()
        else:
            st.caption("모든 등록 상품이 장바구니에 있습니다.")

        st.divider()

        # 11. 장바구니 상품
        total_count = 0
        total_price = 0

        for class_id in sorted(st.session_state.cart_ids):

            product = product_dict[class_id]
            name = product["name"]
            price = int(product["price"])

            st.write(f"**{name}** — {price:,}원")

            qty_col, delete_col = st.columns([4, 1])

            with qty_col:
                quantity = st.number_input(
                    f"{name} 수량",
                    min_value=0,
                    max_value=99,
                    step=1,
                    key=f"qty_{class_id}"
                )

            with delete_col:
                st.write("삭제")
                if st.button(
                    "🗑️",
                    key=f"delete_{class_id}"
                ):
                    st.session_state.cart_ids.remove(
                        class_id
                    )
                    st.session_state.pop(
                        f"qty_{class_id}", None
                    )
                    st.rerun()

            subtotal = quantity * price

            total_count += quantity
            total_price += subtotal

            st.caption(f"소계: {subtotal:,}원")
            st.divider()

        # 12. 최종 결제 금액
        st.metric(
            "총 상품 수",
            f"{total_count}개"
        )

        st.metric(
            "총 결제 예정 금액",
            f"{total_price:,}원"
        )

        if st.button(
            "🗑 장바구니 전체 초기화",
            use_container_width=True
        ):
            clear_cart()
            st.rerun()

        st.caption(
            "실제 결제는 진행되지 않습니다."
        )

else:
    st.info("빵 사진을 업로드하면 AI 인식이 시작됩니다.")
