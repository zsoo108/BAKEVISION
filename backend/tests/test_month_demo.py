import tempfile
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.services.month_demo import hourly_forecast


class MonthDemoTests(unittest.TestCase):
    def test_hourly_forecast_uses_only_matching_weekdays_and_preserves_totals(self):
        target = date(2027, 1, 1)
        days = [dict(date='2026-12-04', hourly={8: 2, 21: 1}),
                dict(date='2026-12-11', hourly={8: 1, 12: 4}),
                dict(date='2026-12-18', hourly={8: 1}),
                dict(date='2026-12-25', hourly={12: 1}),
                dict(date='2026-12-31', hourly={7: 300}),
                dict(date='2026-11-27', hourly={8: 100})]
        self.assertEqual(hourly_forecast(days, target, 17), [
            dict(hour=8, quantity=7), dict(hour=12, quantity=8), dict(hour=21, quantity=2)])
        self.assertEqual(hourly_forecast(days[1:], target, 17), [])
        self.assertEqual(hourly_forecast([], target, 17), [])
        for day in days:
            day['hourly'] = {12: 1, 8: 1}
        self.assertEqual(hourly_forecast(days, target, 1), [
            dict(hour=8, quantity=1), dict(hour=12, quantity=0)])
        self.assertEqual(sum(r['quantity'] for r in hourly_forecast(days, target, 0)), 0)
        for day in days:
            day['hourly'] = {8: 0}
        self.assertEqual(hourly_forecast(days, target, 10), [])


    @patch('backend.database.store.datetime', wraps=datetime)
    @patch('backend.main.datetime', wraps=datetime)
    def test_consistent_totals_forecast_and_separate_orders(self, api_time, store_time):
        now = datetime.fromisoformat('2026-12-30T17:00:00+09:00')
        api_time.now.return_value = store_time.now.return_value = now
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/'demo.db')) as client:
            url = '/api/analytics/demo-month'
            data = client.get(url).json()
            self.assertEqual(data, client.get(url).json())
            self.assertEqual(data['data_type'], 'pos_with_synthetic')
            summary = data['summary']
            days = summary['daily']
            self.assertEqual(len(days), 30)
            forecast = client.get('/api/forecast/month').json()
            target = date.fromisoformat(forecast['target_date'])
            self.assertEqual([d['date'] for d in days],
                             [(target-timedelta(days=i)).isoformat() for i in range(30,0,-1)])
            self.assertEqual(summary['total_revenue'], sum(d['revenue'] for d in days))
            self.assertEqual(summary['total_revenue'], sum(p['revenue'] for p in data['products']))
            self.assertEqual(summary['total_quantity'], sum(h['quantity'] for h in summary['hourly']))
            self.assertEqual(summary['total_quantity'], sum(p['quantity'] for p in data['products']))
            self.assertEqual(summary['order_count'], sum(d['order_count'] for d in days))
            self.assertEqual(len(forecast['products']), 14)
            # Verify the API against the public one-day totals, not the 30-day average.
            by_hour = {}
            for weeks in range(1, 5):
                day = (target - timedelta(weeks=weeks)).isoformat()
                history = client.get(url, params={'start_date':day, 'end_date':day}).json()
                for row in history['summary']['hourly']:
                    by_hour[row['hour']] = by_hour.get(row['hour'], 0) + row['quantity']
            total = sum(p['quantity'] for p in forecast['products'])
            self.assertEqual([h['hour'] for h in forecast['hourly']], sorted(by_hour))
            self.assertEqual(sum(h['quantity'] for h in forecast['hourly']), total)
            for h in forecast['hourly']:
                self.assertLess(abs(h['quantity'] - total*by_hour[h['hour']]/sum(by_hour.values())), 1)
            self.assertEqual(sum(p['method']=='LightGBM' for p in forecast['products']), 8)
            for p in forecast['products']:
                self.assertEqual(p['total'], sum(d['quantities'].get(str(p['product_id']),0) for d in days))
                evidence = p['evidence']
                actual = [dict(date=d['date'], quantity=d['quantities'].get(str(p['product_id']), 0)) for d in days]
                self.assertEqual(evidence['recent'], actual[-14:])
                self.assertEqual(evidence['weekdays'], [d for d in actual if date.fromisoformat(d['date']).weekday() == target.weekday()])
                self.assertEqual(evidence['weather_change'], 0)
                if p['method'] != 'weekday_mean':
                    self.assertGreaterEqual(evidence['all_days_estimate'], 0)
                    self.assertEqual(evidence['before_weather'], p['quantity'])
                    continue
                self.assertIsNone(evidence['all_days_estimate'])
                counts = [d['quantities'].get(str(p['product_id']), 0) for d in days
                          if date.fromisoformat(d['date']).weekday() == target.weekday()]
                self.assertEqual(len(counts), 4)
                self.assertEqual(p['quantity'], int(sum(counts)/4 + .5))
            week = client.get(url, params={'start_date': days[-7]['date']}).json()
            self.assertEqual(week['summary']['daily'], days[-7:])
            self.assertEqual(client.get('/api/forecast/month').json(), forecast)
            self.assertEqual(client.get('/api/analytics/summary').json()['order_count'], 0)
            self.assertEqual(client.get(url, params={'start_date': '2026-01-02', 'end_date': '2026-01-01'}).status_code, 422)

            store = client.app.state.store
            a, b = store.products()[:2]
            price = a['price'] * 2 + b['price']
            for _ in range(2):
                store.create_order('test-month-order-1', [dict(product_id=a['id'], quantity=2),
                                                         dict(product_id=b['id'], quantity=1)], price)
            updated = client.get(url).json()['summary']
            self.assertEqual(updated['order_count'], summary['order_count']+1)
            self.assertEqual(updated['total_quantity'], summary['total_quantity']+3)
            for key in ('total_revenue', 'today_revenue', 'month_revenue'):
                self.assertEqual(updated[key], summary[key]+price)
            params = dict(start_date=days[0]['date'], end_date=days[-1]['date'], limit=100)
            orders = client.get('/api/sales/orders', params=params).json()
            self.assertEqual(orders['total'], updated['order_count'])
            self.assertEqual(orders['orders'][0]['id'], 1)
            for order in orders['orders'][:3]:
                self.assertLessEqual(datetime.fromisoformat(order['created_at']), now)
                detail = client.get(f"/api/sales/orders/{order['id']}").json()
                self.assertEqual(order, detail)
                self.assertEqual(sum(i['subtotal'] for i in detail['items']), order['total_amount'])
            from backend.services.forecast_features import predict_bundle
            with patch('backend.services.forecast_features.predict_bundle', wraps=predict_bundle) as model:
                fresh = client.get('/api/forecast/month').json()
                frame = model.call_args.args[1]
                from backend.services.forecast_features import FEATURES
            self.assertEqual(len(frame), 7*8)
            self.assertEqual(set(frame.day_of_week), set(range(7)))
            self.assertTrue((frame.is_weekend == (frame.day_of_week >= 5)).all())
            bundle = client.app.state.forecast_demo.bundle
            all_days = predict_bundle(bundle, frame).reshape(7, 8)
            on_target = predict_bundle(bundle, frame[frame.day_of_week == target.weekday()])
            for i, (_, group) in enumerate(frame.groupby('class_id')):
                fixed = group[FEATURES].drop(columns=['day_of_week','is_weekend'])
                self.assertEqual(len(fixed.drop_duplicates()), 1)
                row = next(r for r in fresh['products'] if r['class_id']==group.iloc[0].class_id)
                self.assertEqual(row['quantity'], int(on_target[i]+.5))
                self.assertEqual(row['evidence']['all_days_estimate'], round(float(all_days[:,i].mean()),1))
            self.assertEqual(frame.iloc[0].lag_1, updated['daily'][-1]['quantities'][str(a['id'])])
            self.assertEqual(sum(p['total'] for p in fresh['products']), updated['total_quantity'])
            self.assertEqual(store.orders()['total'], 1)

    @patch('backend.main.tomorrow_forecast')
    @patch('backend.main.predict_weather_demo')
    def test_weather_ratio_and_offline_fallback(self, predict, weather):
        from backend.database.store import DomainError
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/'demo.db')) as client:
            weather.side_effect = DomainError(503, 'weather_timeout', 'timeout')
            base = client.get('/api/forecast/tomorrow?region=4111700000').json()
            self.assertEqual(base['weather_issue'], 'weather_timeout')
            self.assertIn('영통구', base['forecast_region'])
            self.assertIsNone(base['weather'])
            predict.assert_not_called()
            weather.side_effect = None
            weather.return_value = {'date': base['target_date']}
            predict.return_value = {'products': [dict(class_id=i, base=100, adjusted=80) for i in range(8)]}
            adjusted = client.get('/api/forecast/tomorrow?region=4111700000').json()
            self.assertEqual(len(adjusted['products']), 14)
            for result in (base, adjusted):
                self.assertGreater(len(result['hourly']), 0)
                self.assertEqual(sum(r['quantity'] for r in result['hourly']),
                                 sum(p['quantity'] for p in result['products']))
            self.assertEqual(sum(p['weather_applied'] for p in adjusted['products']), 8)
            prices = {p['id']:p['price'] for p in client.app.state.store.products()}
            for a,b in zip(base['products'], adjusted['products'], strict=True):
                expected = round(a['quantity'] * .8) if a['method']=='LightGBM' else a['quantity']
                self.assertEqual(b['quantity'], expected)
                self.assertEqual(b['evidence']['before_weather'], a['quantity'])
                self.assertEqual(b['evidence']['weather_change'], expected-a['quantity'])
                self.assertEqual(b['revenue'], expected*prices[b['product_id']])
                self.assertAlmostEqual(b['difference'], expected-b['average'])


    def test_weather_estimates_when_kma_does_not_give_exact_mm(self):
        from backend.services.weather_demo import predict_weather_demo
        forecast = dict(date='2027-01-01', temperature_min_c=-2, temperature_max_c=5,
                        precipitation_mm=None, weather_code=68)
        predictions = predict_weather_demo(forecast)['products']
        self.assertEqual(len(predictions), 8)
        self.assertTrue(all(0 <= p['adjusted'] for p in predictions))
