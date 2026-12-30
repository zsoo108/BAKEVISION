import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


class MonthDemoTests(unittest.TestCase):
    def test_consistent_totals_forecast_and_separate_orders(self):
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/'demo.db')) as client:
            url = '/api/analytics/demo-month'
            data = client.get(url).json()
            self.assertEqual(data, client.get(url).json())
            self.assertEqual(data['data_type'], 'synthetic_30d')
            summary = data['summary']
            days = summary['daily']
            self.assertEqual(len(days), 30)
            target = date.fromisoformat(data['forecast']['target_date'])
            self.assertEqual([d['date'] for d in days],
                             [(target-timedelta(days=i)).isoformat() for i in range(30,0,-1)])
            self.assertEqual(summary['total_revenue'], sum(d['revenue'] for d in days))
            self.assertEqual(summary['total_revenue'], sum(p['revenue'] for p in data['products']))
            self.assertEqual(summary['total_quantity'], sum(h['quantity'] for h in summary['hourly']))
            self.assertEqual(summary['total_quantity'], sum(p['quantity'] for p in data['products']))
            self.assertEqual(summary['order_count'], sum(d['order_count'] for d in days))
            self.assertEqual(len(data['forecast']['products']), 14)
            for p in data['forecast']['products']:
                counts = [d['quantities'].get(str(p['product_id']), 0) for d in days
                          if date.fromisoformat(d['date']).weekday() == target.weekday()]
                self.assertEqual(len(counts), 4)
                self.assertEqual(p['quantity'], int(sum(counts)/4 + .5))
            week = client.get(url, params={'start_date': days[-7]['date']}).json()
            self.assertEqual(week['summary']['daily'], days[-7:])
            self.assertEqual(week['forecast'], data['forecast'])
            self.assertEqual(client.get('/api/analytics/summary').json()['order_count'], 0)
            self.assertEqual(client.get(url, params={'start_date': '2026-01-02', 'end_date': '2026-01-01'}).status_code, 422)
