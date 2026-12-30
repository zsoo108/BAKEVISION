import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from backend.main import create_app
from backend.services.forecast_demo import ForecastDemo, ROOT
from backend.services.forecast_features import (FEATURES, validate_sales, build_features, next_day_features,
                                               production_quantity, predict_bundle, metrics)
from backend.database.store import DomainError
from scripts.train_forecast_demo import synthetic_sales

ARTIFACT = ROOT/'artifacts/forecast_demo/20261116_seed42_v1'


class ForecastDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ARTIFACT/'manifest.json').read_text(encoding='utf-8'))
        cls.raw = pd.read_csv(ROOT/cls.manifest['sales_csv'])
        cls.catalog = cls.manifest['catalog']
        cls.sales = validate_sales(cls.raw, cls.catalog)

    def test_data_contract_and_exact_seed_reproduction(self):
        self.assertEqual(len(self.raw), 960)
        self.assertEqual(self.sales.date.nunique(), 120)
        self.assertEqual(set(self.sales.class_id), set(range(8)))
        self.assertFalse(self.raw.isna().any().any())
        pd.testing.assert_frame_equal(self.raw, synthetic_sales(self.catalog, self.manifest['data_end'], 42))
        for modified in [pd.concat([self.raw,self.raw.iloc[:1]]),self.raw.iloc[1:]]:
            with self.assertRaises(ValueError): validate_sales(modified, self.catalog)
        bad=self.raw.copy();bad.loc[0,'quantity_sold']=-1
        with self.assertRaises(ValueError):validate_sales(bad,self.catalog)
        bad=self.raw.copy();bad.loc[0,'product_name']='wrong'
        with self.assertRaises(ValueError):validate_sales(bad,self.catalog)

    def test_lag_and_rolling_do_not_use_current_or_future_targets(self):
        target=pd.Timestamp('2026-11-05')
        original=build_features(self.sales)
        changed=self.sales.copy();changed.loc[changed.date>=target,'quantity_sold']+=100000
        mutated=build_features(changed)
        pd.testing.assert_frame_equal(original[original.date==target][FEATURES].reset_index(drop=True),
                                      mutated[mutated.date==target][FEATURES].reset_index(drop=True))
        one=self.sales[(self.sales.class_id==0)&(self.sales.date<target)].tail(14).quantity_sold.to_numpy()
        row=original[(original.date==target)&(original.class_id==0)].iloc[0]
        self.assertEqual(row.lag_1,one[-1]);self.assertAlmostEqual(row.mean_7,one[-7:].mean())
        self.assertAlmostEqual(row.mean_14,one.mean());self.assertAlmostEqual(row.std_7,one[-7:].std(ddof=0))
        self.assertAlmostEqual(row.trend_recent,one[-7:].mean()-one[:7].mean())

    def test_explicit_origin_truncates_future_rows_before_inference(self):
        origin=date(2026,11,5)
        changed=self.sales.copy();changed.loc[changed.date>pd.Timestamp(origin),'quantity_sold']=999999
        a=next_day_features(self.sales,origin);b=next_day_features(changed,origin)
        pd.testing.assert_frame_equal(a[FEATURES],b[FEATURES])
        self.assertEqual(a.date.unique().tolist(),[pd.Timestamp(origin+timedelta(days=1))])
        with self.assertRaises(ValueError):next_day_features(self.sales,self.sales.date.min())

    def test_common_time_boundaries_selection_and_saved_model_reloading(self):
        splits=self.manifest['splits']
        self.assertLess(splits['train']['end'],splits['validation']['start'])
        self.assertLess(splits['validation']['end'],splits['test']['start'])
        self.assertEqual([splits[s]['rows'] for s in ['train','validation','test']],[608,120,120])
        frame=build_features(self.sales)
        for split in splits.values():
            subset=frame[frame.date.between(split['start'],split['end'])]
            self.assertTrue(subset.groupby('date').class_id.nunique().eq(8).all())
        frozen=json.loads((ARTIFACT/'selection_before_test.json').read_text(encoding='utf-8'))
        chosen=min(frozen['validation'],key=lambda m:(frozen['validation'][m]['wape_percent'],frozen['validation'][m]['mae']))
        self.assertEqual(chosen,self.manifest['selected_model'])
        sample=next_day_features(self.sales,self.manifest['data_end'])
        a=joblib.load(ARTIFACT/'selected.joblib');b=joblib.load(ARTIFACT/f'{chosen.lower()}.joblib')
        np.testing.assert_array_equal(predict_bundle(a,sample),predict_bundle(b,sample))
        self.assertEqual(self.manifest['reload_max_abs_error'],0)

    def test_negative_ceiling_and_zero_denominator(self):
        self.assertEqual([production_quantity(x) for x in [-3,0,.01,2,2.01]],[0,0,1,2,3])
        self.assertIsNone(metrics([0,0],[0,1])['wape_percent'])
        for value in [float('nan'),float('inf')]:
            with self.assertRaises(ValueError):production_quantity(value)


class ForecastApiTests(unittest.TestCase):
    def test_weekly_order_source_filters_inclusive_seoul_dates_and_completed_status(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"backend") as tmp:
            app = create_app(Path(tmp)/'sales.sqlite3')
            with TestClient(app) as client:
                with app.state.store.connect() as db:
                    db.execute('PRAGMA ignore_check_constraints=ON')
                    for order_id, timestamp, status, class_id, quantity in [
                        (1, '2026-11-13T23:59:59+09:00', 'paid_simulated', 0, 7),
                        (2, '2026-11-14T00:00:00+09:00', 'paid_simulated', 0, 2),
                        (3, '2026-11-14T08:00:00+09:00', 'paid_simulated', 1, 3),
                        (4, '2026-11-20T23:59:59.999999+09:00', 'paid_simulated', 1, 6),
                        (5, '2026-11-21T00:00:00+09:00', 'paid_simulated', 0, 8),
                        (6, '2026-11-17T12:00:00+09:00', 'cancelled', 0, 9),
                        (7, '2026-11-18T12:00:00+09:00', 'pending', 0, 9),
                        (8, '2026-11-19T12:00:00+09:00', 'failed', 0, 9),
                    ]:
                        db.execute('INSERT INTO orders VALUES (?,?,?,?,?,?,?)',
                                   (order_id, str(order_id), 'hash', status, timestamp, 0, quantity))
                        db.execute('''INSERT INTO order_items(order_id, product_id, name, unit_price, quantity, subtotal)
                                      SELECT ?,id,name,price,?,0 FROM products WHERE class_id=?''',
                                   (order_id, quantity, class_id))
                response = client.get('/api/orders?start_date=2026-11-14&end_date=2026-11-20')
                self.assertEqual(response.status_code, 200)
                orders = response.json()['orders']
                self.assertEqual([order['id'] for order in orders], [4, 3, 2])
                self.assertEqual([order['items'][0]['quantity'] for order in orders], [6, 3, 2])
                empty = client.get('/api/orders?start_date=2026-11-06&end_date=2026-11-12')
                self.assertEqual(empty.json()['orders'], [])
                history_url = '/api/analytics/sales-history'
                response = client.get(history_url, params={'start_date':'2026-11-14', 'end_date':'2026-11-20'})
                self.assertEqual(response.status_code, 200)
                history = response.json()
                self.assertEqual(history['data_type'], 'pos_orders')
                self.assertEqual(history['coverage'], {'first_date':'2026-11-13','last_date':'2026-11-21'})
                self.assertEqual([(day['date'],day['order_count'],day['quantity_sold']) for day in history['days']],
                                 [('2026-11-14',2,5),('2026-11-20',1,6)])
                self.assertEqual([(p['class_id'],p['quantity_sold']) for p in history['days'][0]['products']],
                                 [(0,2),(1,3)])
                self.assertEqual(client.get(history_url, params={'start_date':'2026-11-22','end_date':'2026-11-23'}).json()['days'], [])
                self.assertEqual(client.get(history_url, params={'start_date':'2026-11-20','end_date':'2026-11-14'}).status_code, 422)
                readiness = client.get('/api/forecast').json()
                self.assertEqual(readiness['status'], 'insufficient_data')
                self.assertEqual(readiness['data']['order_count'], 5)
                self.assertNotIn('products', readiness)
                self.assertFalse(app.state.forecast_demo.loaded)

    def test_week_matches_next_day_and_ignores_future_observations(self):
        origin = date(2026, 11, 5)
        with tempfile.TemporaryDirectory(dir=ROOT/"backend") as tmp:
            app = create_app(Path(tmp)/'test.sqlite3')
            with TestClient(app) as client:
                response = client.get('/api/forecast/demo', params={'as_of': origin, 'include_week': True})
                self.assertEqual(response.status_code, 200)
                data = response.json()
                days = data['week']['days']
                self.assertEqual([day['date'] for day in days],
                                 [(origin+timedelta(days=i)).isoformat() for i in range(1, 8)])
                self.assertEqual(days[0]['predicted_quantity'], data['summary']['predicted_quantity'])
                self.assertEqual([p['predicted_quantity'] for p in days[0]['products']],
                                 [p['predicted_quantity'] for p in data['products']])
                for day in days:
                    self.assertEqual({p['class_id'] for p in day['products']}, set(range(8)))
                    self.assertEqual(day['predicted_quantity'], sum(p['predicted_quantity'] for p in day['products']))
                demo = app.state.forecast_demo
                demo.sales.loc[demo.sales.date > pd.Timestamp(origin), 'quantity_sold'] = 999999
                filtered = client.get('/api/forecast/demo', params={
                    'as_of': origin, 'include_week': True, 'class_id': 0
                }).json()['week']['days']
                for day, selection in zip(days, filtered, strict=True):
                    self.assertEqual(day['predicted_quantity'], selection['predicted_quantity'])
                    self.assertEqual(selection['products'], [p for p in day['products'] if p['class_id'] == 0])
                self.assertEqual(client.get('/api/forecast/demo?include_week=true&class_id=8').status_code, 404)

    def test_saved_model_api_dates_filters_cache_and_no_order_writes(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"backend") as tmp:
            app=create_app(Path(tmp)/'test.sqlite3')
            with TestClient(app) as client:
                response=client.get('/api/forecast/demo');self.assertEqual(response.status_code,200)
                data=response.json();self.assertEqual(data['data_type'],'synthetic_demo')
                self.assertEqual(data['as_of'],'2026-11-16');self.assertEqual(data['target_date'],'2026-11-17')
                self.assertEqual(len(data['products']),8);self.assertEqual(data['summary']['product_count'],8)
                for row in data['products']:
                    self.assertGreaterEqual(row['predicted_quantity'],0)
                    self.assertEqual(row['recommended_production'],math.ceil(row['predicted_quantity']))
                instance=app.state.forecast_demo.bundle
                specific=client.get('/api/forecast/demo',params={'as_of':'2026-11-05','class_id':0}).json()
                self.assertEqual(specific['target_date'],'2026-11-06');self.assertEqual(len(specific['products']),1)
                self.assertIs(instance,app.state.forecast_demo.bundle)
                self.assertEqual(client.get('/api/forecast/demo?class_id=999').status_code,404)
                for value in ['invalid','2026-07-20','2026-11-17']:
                    self.assertEqual(client.get('/api/forecast/demo',params={'as_of':value}).status_code,422)
                self.assertEqual(client.get('/api/orders').json()['total'],0)
                self.assertEqual(client.get('/api/analytics/summary').json()['total_revenue'],0)
                item = {'product_id':client.get('/api/products').json()['products'][0]['id'],'quantity':2}
                total = client.post('/api/quote', json={'items':[item]}).json()['total_amount']
                payment = client.post('/api/orders', json={'items':[item], 'expected_total':total,
                                                          'idempotency_key':'forecast-isolation-0001'})
                self.assertEqual(payment.status_code,200)
                self.assertEqual(client.get('/api/analytics/summary').json()['today_revenue'],total)
                self.assertEqual(client.get('/api/forecast/demo').json()['products'],data['products'])
                # Legacy data-readiness endpoint remains compatible.
                self.assertEqual(client.get('/api/forecast').json()['status'],'insufficient_data')

    def test_model_missing_and_failed_prediction_have_explicit_errors(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"backend") as tmp:
            app=create_app(Path(tmp)/'test.sqlite3')
            app.state.forecast_demo=ForecastDemo(Path(tmp)/'missing')
            with TestClient(app) as client:
                response=client.get('/api/forecast/demo')
                self.assertEqual(response.status_code,503)
                self.assertEqual(response.json()['error']['code'],'forecast_model_missing')
                self.assertEqual(client.get('/api/orders').json()['total'],0)
                demo=ForecastDemo();demo._load()
                class InvalidModel:
                    def predict(self, frame):return np.full(len(frame),np.nan)
                demo.bundle={'name':'LightGBM','model':InvalidModel()};app.state.forecast_demo=demo
                with self.assertLogs('backend.services.forecast_demo',level='ERROR'):
                    failure=client.get('/api/forecast/demo')
                self.assertEqual(failure.status_code,503)
                self.assertEqual(failure.json()['error']['code'],'forecast_inference_failed')


if __name__=='__main__':unittest.main()
