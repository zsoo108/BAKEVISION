import tempfile
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


class MonthDemoTests(unittest.TestCase):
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
            self.assertEqual(sum(p['method']=='LightGBM' for p in forecast['products']), 8)
            for p in forecast['products']:
                self.assertEqual(p['total'], sum(d['quantities'].get(str(p['product_id']),0) for d in days))
                if p['method'] != 'weekday_mean':
                    continue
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
                self.assertEqual(frame.iloc[0].lag_1, updated['daily'][-1]['quantities'][str(a['id'])])
            self.assertEqual(sum(p['total'] for p in fresh['products']), updated['total_quantity'])
            self.assertEqual(store.orders()['total'], 1)
