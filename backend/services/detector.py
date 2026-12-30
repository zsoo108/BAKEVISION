import base64
import io
import os
import logging
import threading
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from backend.database.store import DomainError

# Preserve Pillow's reader before Ultralytics patches Image.open on first load.
PIL_OPEN = Image.open
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

MODEL_PATH = Path(os.getenv('BAKERY_MODEL_PATH') or Path(__file__).resolve().parents[2] / 'models' / 'best.pt').resolve()
EXPECTED_NAMES = ['bagel', 'croissant', 'custardcreambread', 'pizzabread', 'redbeanbread', 'saltbread', 'soboro', 'whitebread']


class Detector:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()

    @contextmanager
    def inference_slot(self):
        if not self.lock.acquire(blocking=False):
            raise DomainError(429, 'inference_busy', '이전 이미지 분석 중입니다. 잠시 후 다시 시도하세요.')
        try:
            yield
        finally:
            self.lock.release()

    def detect(self, content, confidence, products):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                image = PIL_OPEN(io.BytesIO(content))
                if image.width * image.height > 20_000_000:
                    raise DomainError(413, 'image_too_large', '이미지는 최대 2천만 픽셀입니다.')
                if image.format not in ('JPEG', 'PNG'):
                    raise DomainError(415, 'unsupported_image', 'JPG 또는 PNG 이미지를 사용하세요.')
                from PIL import ImageOps
                image = ImageOps.exif_transpose(image).convert('RGB')
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise DomainError(422, 'invalid_image', '읽을 수 없는 이미지입니다.') from None
        with self.inference_slot():
            try:
                if self.model is None:
                    from ultralytics import YOLO
                    self.model = YOLO(str(MODEL_PATH))
                if list(self.model.names.values()) != EXPECTED_NAMES:
                    raise RuntimeError('Unexpected class mapping')
                result = self.model.predict(source=image, conf=confidence, imgsz=640, verbose=False)[0]
                annotated = Image.fromarray(result.plot()[:, :, ::-1])
            except Exception:
                logging.getLogger(__name__).exception('YOLO inference failed')
                raise DomainError(503, 'inference_unavailable', '모델을 불러오거나 추론할 수 없습니다. 서버 로그와 모델 파일을 확인하세요.') from None
        mapping = {p['class_id']: p for p in products}
        detections, counts, notices = [], Counter(), set()
        for box in result.boxes:
            cid = int(box.cls[0])
            product = mapping.get(cid)
            detections.append(dict(class_id=cid, product_id=product['id'] if product else None,
                                   name=product['name'] if product else '미등록 상품',
                                   confidence=float(box.conf[0]), box=box.xyxy[0].tolist()))
            if product:
                counts[product['id']] += 1
            else:
                notices.add(f'미등록 클래스 {cid}: 장바구니 등록에서 제외했습니다.')
        output = io.BytesIO()
        annotated.save(output, format='PNG')
        return dict(image='data:image/png;base64,' + base64.b64encode(output.getvalue()).decode(),
                    width=image.width, height=image.height, detections=detections,
                    items=[dict(product_id=pid, quantity=q) for pid, q in sorted(counts.items())], warnings=sorted(notices))
