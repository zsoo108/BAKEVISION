"""Read-only YOLO/OpenAI comparison; the retired ETRI endpoint is never called."""
import base64
import io
import time
import warnings
from PIL import Image, ImageOps, UnidentifiedImageError
from backend.database.store import DomainError
from backend.services.detector import PIL_OPEN, EXPECTED_NAMES
from backend.services.openai_vision import public_status


def provider_status():
    return {
        'provider': 'ETRI Object Detection', 'status': 'service_retired',
        'available': False, 'external_transmission_enabled': False,
        'message': 'ETRI 공식 사이트 종료 안내: 2025-06-30. ETRI 호출은 차단되어 있습니다.',
        'notice_url': 'https://aiopen.etri.re.kr/',
        'catalog_url': 'https://www.data.go.kr/data/15124654/openapi.do',
        'class_system': '일반 객체 80종. cake/donut 등을 BAKEVISION 빵 상품으로 변환하지 않습니다.',
        'relevant_classes': ['sandwich', 'hot dog', 'pizza', 'donut', 'cake'],
        'local_classes': EXPECTED_NAMES,
        'openai': public_status(),
    }


def compare_image(content, confidence, detector, products, external_consent=False, external_client=None):
    # A single EXIF-normalized lossless PNG defines both the display coordinates
    # and local inference input. No source image is written to disk.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with PIL_OPEN(io.BytesIO(content)) as source:
                if source.width * source.height > 20_000_000:
                    raise DomainError(413, 'image_too_large', '이미지는 최대 2천만 픽셀입니다.')
                if source.format not in ('JPEG', 'PNG'):
                    raise DomainError(415, 'unsupported_image', 'JPG 또는 PNG 이미지를 사용하세요.')
                image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise DomainError(422, 'invalid_image', '읽을 수 없는 이미지입니다.') from None
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    canonical = buf.getvalue()
    start = time.perf_counter()
    try:
        raw = detector.detect(canonical, confidence, products)
        local = dict(status='success', detections=raw['detections'], warnings=raw['warnings'])
    except DomainError as error:
        local = dict(status='error', detections=[], error={'code': error.code, 'message': error.message})
    local['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    external = {**public_status(), 'request_sent': False, 'elapsed_ms': None,
                'detections': None, 'status': 'not_requested', 'result_type': 'not_an_api_result'}
    if external_consent and external_client is not None:
        started = time.perf_counter()
        try:
            external = external_client.analyze(canonical, image.width, image.height)
        except DomainError as error:
            external = dict(provider='OpenAI image analysis', status='error', detections=None,
                            request_attempted=getattr(error, 'request_attempted', False),
                            request_sent=None if getattr(error, 'request_attempted', False) else False,
                            result_type='error_not_a_detection_result',
                            error={'code': error.code, 'message': error.message})
        external['elapsed_ms'] = round((time.perf_counter()-started)*1000, 2)
    return dict(
        image='data:image/png;base64,' + base64.b64encode(canonical).decode(),
        width=image.width, height=image.height, coordinate_format='original_pixels_xyxy',
        local=local,
        external=external,
        accuracy_evaluated=False,
        note='클래스 체계가 다르며 탐지 개수만으로 정확도를 비교할 수 없습니다.',
    )
