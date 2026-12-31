"""Run after installing FastAPI; test data uses temporary DBs only."""
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
from backend.main import create_app
from backend.catalog import ACTIVE_CLASSES
from backend.services.dino_clip import DinoClip, photo_clip_configuration


class ApiTests(unittest.TestCase):
    def test_count_review_and_unconfirmed_context_hint_are_camera_only(self):
        png = BytesIO()
        Image.new('RGB', (960, 720)).save(png, 'PNG')

        def runner(image, **kwargs):
            return [
                ([0, 0, 480, 450], .39, ('melonbread', .63), ('croissant', .10)),
                ([500, 0, 810, 240], .39, ('melonbread', .93), ('croissant', .01)),
            ]

        runner.stage_counts = {'count_review_boxes': 2}
        runner.camera_variant_hints = {0: ('chocolatemuffin', .91), 1: ('chocolatemuffin', .91)}
        ids = {'melonbread': 13, 'chocolatemuffin': 8}
        model = DinoClip(lambda: runner, class_ids=ids)
        products = [dict(id=14, class_id=13, name='멜론빵', price=3000),
                    dict(id=9, class_id=8, name='초코머핀', price=3000)]
        camera = model.analyze(png.getvalue(), products, camera=True)
        first, second = camera['detections']
        self.assertTrue(first['camera_count_review'] and second['camera_count_review'])
        self.assertTrue(first['needs_review'])
        self.assertEqual(first['class_id'], 13)
        self.assertEqual(first['camera_alternative'], dict(
            class_id=8, product_id=9, name='초코머핀', source='context', relative_score=.91,
        ))
        self.assertNotIn('camera_alternative', second)
        self.assertEqual(camera['items'], [])
        for options in ({}, {'camera': True, 'trial': True}):
            for detection in model.analyze(png.getvalue(), products, **options)['detections']:
                self.assertNotIn('camera_count_review', detection)
                self.assertNotIn('camera_alternative', detection)

    def test_camera_suggestions_are_optional_and_preserve_primary_result(self):
        def runner(image, *, trial=False, camera=False):
            runner.camera_suggestions = [(19, .45), (19, .449), (1, .95), (9, .8), (99, .8)] if camera else None
            runner.camera_view_changes = {1} if camera and not trial else set()
            return [([1, 1, 12, 12], .19, ('croissant', .31), ('pizzabread', .30))] * 5

        products = [
            dict(id=2, class_id=1, name='크루아상', price=3500),
            dict(id=10, class_id=9, name='비활성', price=3200),
            dict(id=20, class_id=19, name='프레첼', price=3000),
        ]
        png = BytesIO()
        Image.new('RGB', (24, 24)).save(png, 'PNG')
        files = {'file': ('frame.png', png.getvalue(), 'image/png')}
        app = create_app()
        app.state.dino_clip = DinoClip(lambda: runner)
        # No lifespan or database is needed for this multipart request.
        client = TestClient(app)
        self.addCleanup(client.close)
        with patch.object(app.state.store, 'products', return_value=products):
            def detect(**options):
                response = client.post('/api/detect/dino-clip', files=files, data=options)
                self.assertEqual(response.status_code, 200)
                return response.json()

            plain = detect()
            camera = detect(camera='true')
            trial = detect(camera='true', trial='true')
            self.assertEqual(detect(camera='false')['detections'], plain['detections'])
        self.assertNotIn('camera_alternative', plain['detections'][0])
        self.assertEqual(camera['items'], [])
        self.assertEqual(camera['warnings'], [])
        self.assertEqual(camera['detections'][0].pop('camera_alternative'),
                         dict(class_id=19, product_id=20, name='프레첼', probability=.45))
        self.assertTrue(camera['detections'][1].pop('camera_view_changed'))
        self.assertNotIn('camera_view_changed', trial['detections'][1])
        self.assertNotIn('camera_view_changed', plain['detections'][1])
        self.assertEqual(camera['detections'], plain['detections'])
        self.assertTrue(camera['detections'][0]['needs_review'])
        self.assertNotIn('staff_review_required', camera['detections'][0])
        self.assertTrue(trial['detections'][0]['staff_review_required'])
        self.assertEqual(trial['detections'][0]['camera_alternative']['class_id'], 19)

    def test_recovered_closeup_requires_a_strong_class_even_when_the_gap_is_wide(self):
        png = BytesIO()
        Image.new('RGB', (960, 720)).save(png, 'PNG')
        products = [dict(id=2, class_id=1, name='크루아상', price=3500)]
        model = DinoClip(lambda: lambda image, **kwargs: [
            (box, .39, ('croissant', score), ('pizzabread', .10)) for box, score in [
                ([0, 0, 480, 450], .63), ([0, 0, 480, 450], .80), ([0, 0, 180, 150], .63),
            ]
        ])
        camera = model.analyze(png.getvalue(), products, camera=True)
        self.assertEqual([r['needs_review'] for r in camera['detections']], [True, False, False])
        self.assertEqual(camera['items'], [])
        for options in ({}, {'camera': True, 'trial': True}):
            other = model.analyze(png.getvalue(), products, **options)
            self.assertFalse(any(r['needs_review'] for r in other['detections']))

    def test_camera_without_advisor_keeps_unregistered_result_unpriced(self):
        png = BytesIO()
        Image.new('RGB', (24, 24)).save(png, 'PNG')
        model = DinoClip(lambda: lambda image, **kwargs: [
            ([1, 1, 12, 12], .8, ('unknown', .9), ('croissant', .1)),
        ])
        result = model.analyze(png.getvalue(), [], camera=True)
        self.assertTrue(result['warnings'])
        self.assertTrue(result['detections'][0]['needs_review'])
        self.assertIsNone(result['detections'][0]['product_id'])
        self.assertNotIn('camera_alternative', result['detections'][0])
        self.assertEqual(model.analyze(png.getvalue(), [])['warnings'], [])

    def test_dino_clip_maps_and_flags_boxes_without_creating_cart_items(self):
        def runner_factory():
            loads.append(1)
            return lambda image: [
                ([1, 1, 12, 12], .4, ('pizzabread', .31), ('chocolate_muffin', .30)),
                ([13, 1, 25, 12], .5, ('chocolate_muffin', .55), ('croissant', .50)),
                ([13, 13, 25, 25], .6, ('unknown', .8), ('croissant', .1)),
            ]

        loads = []
        png = BytesIO()
        Image.new('RGB', (32, 24)).save(png, 'PNG')
        files = {'file': ('tray.png', png.getvalue(), 'image/png')}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            app = create_app(Path(tmp) / 'photo.sqlite3')
            app.state.dino_clip = DinoClip(runner_factory)
            with TestClient(app) as client:
                response = client.post('/api/detect/dino-clip', files=files)
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result['engine'], 'dino_clip')
                self.assertEqual((result['width'], result['height']), (32, 24))
                self.assertEqual(result['items'], [])
                first, muffin, unknown = result['detections']
                self.assertTrue(first['needs_review'])
                self.assertEqual(first['second_class'], 'chocolatemuffin')
                self.assertEqual(first['box'], [1, 1, 12, 12])
                self.assertEqual(muffin['class_id'], 8)
                self.assertEqual(muffin['product_id'], 9)
                self.assertEqual(muffin['score_gap'], .05)
                self.assertFalse(muffin['needs_review'])
                self.assertTrue(unknown['needs_review'])
                self.assertIsNone(unknown['product_id'])
                again = client.post('/api/detect/dino-clip', files=files).json()
                self.assertIsNone(again['metrics']['model_load_ms'])
                self.assertEqual(loads, [1])
                self.assertEqual(client.get('/api/orders').json()['total'], 0)
                self.assertEqual(client.post('/api/detect/dino-clip', files={'file': ('bad.jpg', b'bad')}).status_code, 422)

    def test_photo_trial_is_opt_in_and_staff_review_uses_dino_score(self):
        calls = []

        def runner(image, *, trial=False):
            calls.append(trial)
            return [
                ([1, 1, 10, 10], .19, ('croissant', .9), ('pizzabread', .05)),
                ([11, 1, 20, 10], .20, ('croissant', .31), ('pizzabread', .30)),
            ]

        png = BytesIO()
        Image.new('RGB', (32, 24)).save(png, 'PNG')
        files = {'file': ('tray.png', png.getvalue(), 'image/png')}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            app = create_app(Path(tmp) / 'trial.sqlite3')
            app.state.dino_clip = DinoClip(lambda: runner)
            with TestClient(app) as client:
                normal = client.post('/api/detect/dino-clip', files=files).json()
                trial = client.post('/api/detect/dino-clip', files=files, data={'trial': 'true'}).json()
                normal_again = client.post('/api/detect/dino-clip', files=files).json()
        self.assertEqual(calls, [False, True, False])
        self.assertNotIn('trial', normal)
        self.assertEqual(normal['detections'], normal_again['detections'])
        self.assertEqual([d['needs_review'] for d in normal['detections']], [False, True])
        self.assertTrue(trial['trial'])
        self.assertEqual(trial['items'], [])
        self.assertEqual([d['staff_review_required'] for d in trial['detections']], [True, False])
        self.assertEqual([d['needs_review'] for d in trial['detections']], [True, False])

    def test_expanded_catalog_and_new_product_quote(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            path = Path(tmp) / 'catalog.sqlite3'
            app = create_app(path)
            with TestClient(app) as client:
                response = client.get('/api/products')
                self.assertEqual(response.status_code, 200)
                products = response.json()['products']
                self.assertEqual([p['class_id'] for p in products], sorted(ACTIVE_CLASSES))
                self.assertEqual(response.json()['recognition']['yolo_class_ids'], list(range(8)))
                self.assertEqual(response.json()['recognition']['photo_candidate_class_ids'], sorted(ACTIVE_CLASSES))
                muffin = next(p for p in products if p['class_id'] == 8)
                items = [{'product_id': muffin['id'], 'quantity': 2}]
                quote = client.post('/api/quote', json={'items': items})
                self.assertEqual(quote.status_code, 200)
                self.assertEqual(quote.json()['total_amount'], 6000)
                self.assertEqual(quote.json()['items'][0]['unit_price'], 3000)
                request = {'items': items, 'idempotency_key': 'catalog-transaction-0001',
                           'expected_total': 6000}
                order = client.post('/api/orders', json=request)
                self.assertEqual(order.status_code, 200)
                self.assertEqual(client.post('/api/orders', json=request).json()['id'], order.json()['id'])
            with TestClient(create_app(path)) as client:
                self.assertEqual(client.get('/api/products').json()['products'], products)

    def test_inactive_sale_rejected_but_history_and_retry_are_preserved(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            app = create_app(Path(tmp) / 'history.sqlite3')
            with TestClient(app) as client:
                with app.state.store.connect() as db:
                    product = db.execute('SELECT * FROM products WHERE class_id=9').fetchone()
                items = [{'product_id': product['id'], 'quantity': 1}]
                original = {'idempotency_key': 'before-deactivation-001', 'items': items, 'expected_total': product['price']}
                with patch('backend.database.store.ACTIVE_CLASSES', ACTIVE_CLASSES | {9}):
                    old = client.post('/api/orders', json=original)
                self.assertEqual(old.status_code, 200)
                self.assertEqual(client.post('/api/orders', json=original).json(), old.json())
                response = client.post('/api/orders', json={**original, 'idempotency_key': 'after-deactivation-001'})
                self.assertEqual((response.status_code, response.json()['error']['code']), (409, 'product_inactive'))
                self.assertEqual(client.post('/api/quote', json={'items': items}).status_code, 409)
                self.assertEqual(client.get('/api/orders').json()['total'], 1)
                self.assertEqual(client.get('/api/analytics/products').json()['top5'][0]['name'], product['name'])

    def test_disabled_photo_candidate_is_unknown_without_fallback(self):
        prompts, ids = photo_clip_configuration()
        png = BytesIO()
        Image.new('RGB', (32, 24)).save(png, 'PNG')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            app = create_app(Path(tmp) / 'photo.sqlite3')
            app.state.dino_clip = DinoClip(lambda: lambda image: [
                ([1, 1, 12, 12], .4, ('sausagebread', .8), ('croissant', .1)),
                ([14, 1, 26, 12], .5, ('pretzel', .8), ('sausagebread', .1)),
            ], clip_prompt_sets=prompts, class_ids=ids)
            with TestClient(app) as client:
                result = client.post('/api/detect/dino-clip', files={'file': ('tray.png', png.getvalue(), 'image/png')})
        self.assertEqual(result.status_code, 200)
        unknown, known = result.json()['detections']
        self.assertEqual(unknown['name'], '미확인 상품')
        self.assertIsNone(unknown['product_id'])
        self.assertIsNone(unknown['predicted_class'])
        self.assertIsNone(known['second_class'])
        self.assertEqual(known['class_id'], 19)

    def test_weather_forecast_filters_products_and_reports_coverage(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            app = create_app(Path(tmp) / 'weather.sqlite3')
            with TestClient(app) as client, patch('backend.main.tomorrow_forecast', return_value={'date': '2026-11-30'}), patch(
                'backend.main.predict_weather_demo', return_value={'products': [{'class_id': 0, 'adjusted': 7}, {'class_id': 9, 'adjusted': 2}]}
            ):
                result = client.get('/api/forecast/demo/weather').json()['recommendation']
                self.assertEqual(result['products'], [{'class_id': 0, 'adjusted': 7}])
                self.assertEqual({p['class_id'] for p in result['unavailable_products']}, ACTIVE_CLASSES - {0})

    def test_contract_and_validation(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            with TestClient(create_app(Path(tmp)/'api.sqlite3')) as client:
                self.assertEqual(client.get('/api/health').status_code,200)
                p=client.get('/api/products').json()['products'][0]
                items=[dict(product_id=p['id'],quantity=2)]
                quote=client.post('/api/quote',json=dict(items=items)).json()
                request=dict(items=items,idempotency_key='api-transaction-0001',expected_total=quote['total_amount'])
                order=client.post('/api/orders',json=request)
                self.assertEqual(order.status_code,200)
                self.assertEqual(client.post('/api/orders',json=request).json()['id'],order.json()['id'])
                self.assertEqual(client.get('/api/orders').json()['total'],1)
                self.assertEqual(client.get(f"/api/orders/{order.json()['id']}").status_code,200)
                self.assertEqual(client.get('/api/analytics/summary').json()['total_revenue'],p['price']*2)
                self.assertEqual(client.get('/api/analytics/products').json()['top5'][0]['quantity'],2)
                self.assertTrue(client.get('/api/analytics/trends').json()['daily'])
                self.assertEqual(client.get('/api/forecast').json()['status'],'insufficient_data')
                self.assertEqual(client.post('/api/quote',json=dict(items=items,total=1)).status_code,422)
                self.assertEqual(client.post('/api/quote',json=dict(items=[dict(product_id=p['id'],quantity=True)])).status_code,422)
                self.assertEqual(client.get('/api/orders?start_date=2026-12-01&end_date=2026-01-01').status_code,422)
                self.assertEqual(client.get('/api/orders/999').status_code,404)
                self.assertEqual(client.post('/api/detect',files={'file':('bad.jpg',b'not an image','image/jpeg')}).status_code,422)


if __name__=='__main__': unittest.main()
