import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from backend.database.store import DomainError, SEOUL, Store
from backend.services.month_demo import generated_orders, ledger, month_demo, month_forecast
from backend.catalog import ACTIVE_CLASSES
from backend.services.detector import Detector, EXPECTED_NAMES, MODEL_PATH
from backend.services.dino_clip_process import DinoClipProcess
from backend.services.forecast_demo import ForecastDemo
from backend.services.detection_compare import compare_image, provider_status
from backend.services.openai_vision import OpenAIVision
from backend.services.weather_forecast import region_name, region_choices, tomorrow_forecast
from backend.services.weather_demo import predict_weather_demo


class Item(BaseModel):
    model_config = ConfigDict(extra='forbid')
    product_id: Annotated[StrictInt, Field(gt=0)]
    quantity: Annotated[StrictInt, Field(ge=1, le=99)]


class Cart(BaseModel):
    model_config = ConfigDict(extra='forbid')
    items: list[Item] = Field(max_length=100)


class Payment(Cart):
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r'^[a-zA-Z0-9_-]+$')
    expected_total: Annotated[StrictInt, Field(ge=0)]


class StockRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    day: date = Field(alias='date')
    idempotency_key: str = Field(min_length=8, max_length=100, pattern=r'^[a-zA-Z0-9_-]+$')


class BatchItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    product_id: Annotated[StrictInt, Field(gt=0)]
    quantity: Annotated[StrictInt, Field(ge=1, le=9999)]
    sell_by: date | None = None


class CloseItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    product_id: Annotated[StrictInt, Field(gt=0)]
    remaining: Annotated[StrictInt, Field(ge=0)]
    donated: Annotated[StrictInt, Field(ge=0)]
    carry_out: Annotated[StrictInt, Field(ge=0)]


class Production(StockRequest):
    items: list[BatchItem] = Field(min_length=1, max_length=100)


class Closing(StockRequest):
    items: list[CloseItem] = Field(min_length=1, max_length=100)


def create_app(db_path=None):
    store = Store(db_path or os.getenv('BAKERY_DB_PATH') or Path(__file__).parent / 'storage' / 'bakery.sqlite3')
    detector = Detector()
    photo_detector = DinoClipProcess()
    forecast_demo = ForecastDemo()

    @asynccontextmanager
    async def lifespan(app):
        store.initialize()
        try:
            yield
        finally:
            photo_detector.close()

    app = FastAPI(title='AI Bakery POS', lifespan=lifespan)
    app.state.store, app.state.detector = store, detector
    app.state.dino_clip = photo_detector
    app.state.forecast_demo = forecast_demo
    app.state.openai_vision = OpenAIVision()
    app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
                       allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])

    @app.exception_handler(DomainError)
    async def domain_error(request, exc):
        return JSONResponse(status_code=exc.status, content={'error': {'code': exc.code, 'message': exc.message}})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(status_code=422, content={'error': {'code': 'invalid_request', 'message': '요청 형식, 날짜, 상품 수량을 확인하세요.'}})

    @app.exception_handler(sqlite3.Error)
    async def storage_error(request, exc):
        return JSONResponse(status_code=503, content={'error': {'code': 'storage_unavailable', 'message': '저장소에 접근할 수 없습니다. 잠시 후 같은 거래로 재시도하세요.'}})

    def period(start_date, end_date):
        if start_date and end_date and start_date > end_date:
            raise DomainError(422, 'invalid_period', '시작일은 종료일 이후일 수 없습니다.')

    @app.get('/api/health')
    def health():
        return dict(status='ok', model_available=MODEL_PATH.is_file())

    @app.get('/api/products')
    def products():
        available = store.products()
        return dict(products=available, recognition=dict(
            yolo_class_ids=[p['class_id'] for p in available if p['class_id'] < len(EXPECTED_NAMES)],
            photo_candidate_class_ids=[p['class_id'] for p in available],
        ))

    @app.post('/api/detect')
    def detect(file: UploadFile = File(...), confidence: float = Form(0.25, ge=0.05, le=0.8)):
        try:
            content = file.file.read(10 * 1024 * 1024 + 1)
            if len(content) > 10 * 1024 * 1024:
                raise DomainError(413, 'file_too_large', '파일은 최대 10MiB입니다.')
            return detector.detect(content, confidence, store.products())
        finally:
            file.file.close()

    @app.post('/api/detect/dino-clip')
    def detect_dino_clip(file: UploadFile = File(...), trial: bool = Form(False), camera: bool = Form(False)):
        try:
            content = file.file.read(10 * 1024 * 1024 + 1)
            if len(content) > 10 * 1024 * 1024:
                raise DomainError(413, 'file_too_large', '파일은 최대 10MiB입니다.')
            options = {'trial': trial}
            if camera:
                options['camera'] = True
            return app.state.dino_clip.analyze(content, store.products(), **options)
        finally:
            file.file.close()

    @app.post('/api/quote')
    def quote(cart: Cart):
        return store.quote([i.model_dump() for i in cart.items])

    @app.get('/api/dev/detection-comparison/status')
    def detection_comparison_status():
        return provider_status()

    @app.post('/api/dev/detection-comparison')
    def detection_comparison(file: UploadFile = File(...), confidence: float = Form(0.25, ge=0.05, le=0.8), external_consent: bool = Form(False)):
        try:
            content = file.file.read(10 * 1024 * 1024 + 1)
            if len(content) > 10 * 1024 * 1024:
                raise DomainError(413, 'file_too_large', '파일은 최대 10MiB입니다.')
            return compare_image(content, confidence, app.state.detector, store.products(), external_consent, app.state.openai_vision)
        finally:
            file.file.close()

    @app.get('/api/inventory')
    def inventory(day: date | None = Query(None, alias='date')):
        return store.inventory_state(day)

    @app.post('/api/inventory/production')
    def production(batch: Production):
        return store.change_inventory('production', batch.day, batch.idempotency_key,
                                      [item.model_dump(mode='json', exclude_none=True) for item in batch.items])

    @app.post('/api/inventory/close')
    def close_inventory(closing: Closing):
        return store.change_inventory('close', closing.day, closing.idempotency_key,
                                      [item.model_dump() for item in closing.items])

    @app.post('/api/orders')
    def payment(cart: Payment):
        return store.create_order(cart.idempotency_key, [i.model_dump() for i in cart.items], cart.expected_total)

    @app.get('/api/orders')
    def orders(start_date: date | None = None, end_date: date | None = None,
               limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        period(start_date, end_date)
        return store.orders(start_date, end_date, limit, offset)

    @app.get('/api/orders/{order_id}')
    def order(order_id: int):
        return store.order(order_id)

    @app.get('/api/sales/orders')
    def sales_orders(start_date: date, end_date: date, limit: int = Query(50, ge=1, le=100),
                     offset: int = Query(0, ge=0)):
        period(start_date, end_date)
        orders = ledger(store, datetime.now(SEOUL), start_date, end_date)
        orders.sort(key=lambda row: row['created_at'], reverse=True)
        return dict(orders=orders[offset:offset+limit], total=len(orders), limit=limit, offset=offset)

    @app.get('/api/sales/orders/{order_id}')
    def sales_order(order_id: str):
        if order_id.isdecimal() and len(order_id) <= 18:
            return store.order(int(order_id))
        for order in generated_orders(store.products(), datetime.now(SEOUL)):
            if order['id'] == order_id:
                return order
        raise DomainError(404, 'order_not_found', '주문이 없습니다.')

    @app.get('/api/analytics/demo-month')
    def demo_month(start_date: date | None = None, end_date: date | None = None):
        period(start_date, end_date)
        result = month_demo(store, datetime.now(SEOUL), start_date, end_date)
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.get('/api/forecast/month')
    def forecast_month():
        result = month_forecast(store, datetime.now(SEOUL), app.state.forecast_demo)
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.get('/api/forecast/regions')
    def forecast_regions():
        return region_choices()

    @app.get('/api/forecast/tomorrow')
    def unified_forecast(region: str | None = Query(None, max_length=10)):
        now = datetime.now(SEOUL)
        weather, adjustments, issue, point = None, [], None, None
        try:
            point = region_name(region)
            weather = tomorrow_forecast(now, region_code=region)
            adjustments = predict_weather_demo(weather)['products']
        except DomainError as error:
            if error.status != 503:
                raise
            # Never substitute another provider or expose upstream request details.
            issue = error.code
        result = month_forecast(store, now, app.state.forecast_demo, adjustments)
        return JSONResponse(dict(result, weather=weather, weather_issue=issue,
                                 forecast_region=point, region_code=region),
                            headers={'Cache-Control': 'no-store'})

    @app.get('/api/analytics/summary')
    def summary(start_date: date | None = None, end_date: date | None = None):
        period(start_date, end_date)
        return store.analytics(start_date, end_date)[0]

    @app.get('/api/analytics/products')
    def product_stats(start_date: date | None = None, end_date: date | None = None):
        period(start_date, end_date)
        return store.analytics(start_date, end_date)[1]

    @app.get('/api/analytics/trends')
    def trends(start_date: date | None = None, end_date: date | None = None):
        period(start_date, end_date)
        data = store.analytics(start_date, end_date)[0]
        return dict(daily=data['daily'], hourly=data['hourly'])

    @app.get('/api/analytics/sales-history')
    def sales_history(start_date: date, end_date: date):
        period(start_date, end_date)
        return store.sales_history(start_date, end_date)

    @app.get('/api/forecast/weather')
    def forecast_weather():
        return JSONResponse(tomorrow_forecast(), headers={'Cache-Control': 'no-store'})

    @app.get('/api/forecast/demo/weather')
    def demo_weather_forecast():
        weather = tomorrow_forecast()
        try:
            recommendation = predict_weather_demo(weather)
        except DomainError as error:
            return JSONResponse(dict(weather=weather, recommendation=None,
                                     prediction_error=dict(code=error.code, message=error.message)),
                                headers={'Cache-Control': 'no-store'})
        available = {p['class_id']: p for p in store.products()}
        predictions = [row for row in recommendation['products'] if row['class_id'] in available]
        recommended = {row['class_id'] for row in predictions}
        recommendation = {**recommendation,
                          'products': predictions,
                          'unavailable_products': [
                              dict(class_id=p['class_id'], product_name=p['name'])
                              for p in available.values() if p['class_id'] not in recommended
                          ]}
        return JSONResponse(dict(weather=weather, recommendation=recommendation), headers={'Cache-Control': 'no-store'})

    @app.get('/api/forecast/demo')
    def demo_forecast(as_of: date | None = None, class_id: int | None = None, include_week: bool = False):
        if class_id is not None and class_id not in ACTIVE_CLASSES:
            raise DomainError(404, 'forecast_product_not_found', '현재 판매하지 않는 상품입니다.')
        return app.state.forecast_demo.predict(as_of, class_id, include_week=include_week)

    @app.get('/api/forecast')
    def forecast(product_id: int | None = None):
        if product_id is not None and product_id not in {p['id'] for p in store.products()}:
            raise DomainError(404, 'product_not_found', '등록되지 않은 상품입니다.')
        return store.forecast_status()

    return app


app = create_app()
