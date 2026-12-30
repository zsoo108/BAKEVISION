
from ultralytics import YOLO
from collections import Counter
import pandas as pd

# 1. 학습된 YOLO 모델 불러오기
model = YOLO("models/best.pt")

# 2. 상품 데이터 불러오기
products = pd.read_csv("products.csv")
product_dict = products.set_index("class_id").to_dict("index")

# 3. 테스트 이미지 예측
results = model.predict(
    source="test_bread.jpg",
    conf=0.25,
    imgsz=640
)

# 4. 빵 종류별 개수 집계
counts = Counter()

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        counts[class_id] += 1

# 5. 가격 계산
total_price = 0

print("\n===== AI Bakery POS =====")

for class_id, count in sorted(counts.items()):
    if class_id not in product_dict:
        print(f"등록되지 않은 상품: {class_id}")
        continue

    product = product_dict[class_id]
    name = product["name"]
    price = int(product["price"])

    subtotal = price * count
    total_price += subtotal

    print(
        f"{name}: {count}개 × {price:,}원"
        f" = {subtotal:,}원"
    )

print("-------------------------")
print(f"총 상품 수: {sum(counts.values())}개")
print(f"총 결제 금액: {total_price:,}원")
