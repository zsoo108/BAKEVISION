"""Inventory integration checks. Each test owns a temporary POS and inventory DB."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.database.store import SEOUL
from backend.main import create_app


class InventoryTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]))
        self.clock = self.enterContext(patch('backend.database.store.datetime', wraps=datetime))
        self.clock.now.return_value = datetime(2026, 12, 31, 23, 57, tzinfo=SEOUL)
        self.day = self.clock.now.return_value.date().isoformat()
        self.client = self.enterContext(TestClient(create_app(Path(root) / 'pos.sqlite3')))
        self.a, self.b = self.client.app.state.store.products()[:2]

    def snapshot(self, day=None):
        response = self.client.get('/api/inventory', params={'date': day} if day else {})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def row(self, product, day=None):
        return next(i for i in self.snapshot(day)['items'] if i['product_id'] == product['id'])

    def produce(self, amount, key='production-batch-01', sell_by=None, **overrides):
        body = dict(date=self.day, idempotency_key=key,
                    items=[dict(product_id=self.a['id'], quantity=amount)])
        if sell_by is not None:
            body['items'][0]['sell_by'] = sell_by
        return self.client.post('/api/inventory/production', json={**body, **overrides})

    def pay(self, amount, key='pos-transaction-01', product=None):
        product = product or self.a
        return self.client.post('/api/orders', json=dict(
            idempotency_key=key, expected_total=product['price'] * amount,
            items=[dict(product_id=product['id'], quantity=amount)]))

    def close(self, remaining, donated=0, carry_out=0, extra_items=()):
        item = dict(product_id=self.a['id'], remaining=remaining, donated=donated, carry_out=carry_out)
        return self.client.post('/api/inventory/close', json=dict(
            date=self.day, idempotency_key=f'close-inventory-{self.day}', items=[item, *extra_items]))

    def test_retries_and_restock_after_sellout(self):
        self.assertEqual(self.snapshot()['totals']['sold'], 0)
        for _ in range(2):
            self.assertEqual(self.produce(7).status_code, 200)
        self.assertEqual(self.produce(8).status_code, 409)
        for _ in range(2):
            self.assertEqual(self.pay(2).status_code, 200)
        item = self.row(self.a)
        self.assertEqual((item['produced'], item['sold'], item['remaining']), (7, 2, 5))
        self.assertIsNone(item['sold_out_at'])
        failed = self.pay(6, 'pos-transaction-02')
        self.assertEqual((failed.status_code, failed.json()['error']['code']), (409, 'insufficient_stock'))
        self.assertEqual(self.pay(5, 'pos-transaction-03').status_code, 200)
        sold_out = self.row(self.a)
        self.assertEqual(sold_out['remaining'], 0)
        self.assertEqual(datetime.fromisoformat(sold_out['sold_out_at']), self.clock.now.return_value)
        self.assertEqual(self.produce(3, 'production-batch-02').status_code, 200)
        self.assertEqual(self.row(self.a)['remaining'], 3)

    def test_register_after_sale_without_losing_orders(self):
        self.assertEqual(self.pay(3).status_code, 200)
        self.assertFalse(self.row(self.a)['tracked'])
        self.assertIsNone(self.row(self.a)['remaining'])
        self.assertEqual(self.produce(2).status_code, 409)
        self.assertEqual(self.produce(10).status_code, 200)
        self.assertEqual(self.row(self.a)['remaining'], 7)
        self.assertEqual(self.pay(1, 'pos-transaction-02', self.b).status_code, 200)
        self.assertEqual(self.row(self.b)['sold'], 1)
        self.assertFalse(self.row(self.b)['tracked'])

    def test_concurrent_orders_cannot_both_sell_the_last_bread(self):
        self.assertEqual(self.produce(1).status_code, 200)
        gate = Barrier(2, timeout=5)

        def attempt(number):
            gate.wait()
            return self.pay(1, f'concurrent-order-{number}').status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(attempt, (1, 2))), [200, 409])
        self.assertEqual(self.client.get('/api/orders').json()['total'], 1)
        self.assertEqual(self.row(self.a)['remaining'], 0)

    def test_closing_snapshot_disposal_carry_and_seoul_midnight(self):
        self.assertEqual(self.produce(8, sell_by='2027-01-01').status_code, 200)
        self.assertEqual(self.pay(2).status_code, 200)
        self.assertEqual(self.close(8).status_code, 409)
        self.assertIn(self.close(6, donated=3, carry_out=4).status_code, (409, 422))
        self.assertFalse(self.snapshot()['closed'])
        for _ in range(2):
            self.assertEqual(self.close(6, donated=1, carry_out=3).status_code, 200)
        totals = self.snapshot()['totals']
        self.assertEqual((totals['discarded'], totals['donated'], totals['carry_out']), (2, 1, 3))
        self.assertEqual(totals['discard_rate'], 25)
        self.assertEqual(self.pay(2).status_code, 200)  # Existing receipt after closing.
        for response in (self.pay(1, 'pos-transaction-02'), self.produce(1, 'production-batch-02')):
            self.assertEqual((response.status_code, response.json()['error']['code']), (409, 'inventory_closed'))

        self.clock.now.return_value += timedelta(minutes=3)
        self.assertTrue(self.snapshot(self.day)['closed'])
        self.assertFalse(self.snapshot()['closed'])
        item = self.row(self.a)
        self.assertEqual((item['carry_in'], item['produced'], item['sold'], item['remaining']), (3, 0, 0, 3))
        self.assertEqual(self.pay(1, 'pos-transaction-03').status_code, 200)
        self.assertEqual(self.row(self.a)['remaining'], 2)
        self.assertEqual(self.row(self.a, self.day)['sold'], 2)

    def test_multiday_fifo_preserves_production_and_deadline(self):
        self.assertEqual(self.produce(6, sell_by='2027-01-02').status_code, 200)
        self.assertEqual(self.close(6, carry_out=6).status_code, 200)
        self.clock.now.return_value += timedelta(minutes=3)
        self.day = '2027-01-01'
        for _ in range(2):
            self.assertEqual(self.produce(4, 'production-batch-02', sell_by='2027-01-03').status_code, 200)
        self.assertEqual(self.pay(1).status_code, 200)
        item = self.row(self.a)
        self.assertEqual((item['today_sold'], item['today_remaining'], item['carry_limit']), (0, 4, 9))
        # Keep the four newest loaves and three of yesterday's five.
        for _ in range(2):
            self.assertEqual(self.close(9, carry_out=7).status_code, 200)
        self.assertEqual(self.row(self.a)['remaining'], 0)
        self.assertEqual(self.snapshot()['carry_batches'][0]['remaining'], 0)

        self.clock.now.return_value += timedelta(days=1)
        self.day = '2027-01-02'
        self.assertEqual(self.produce(3, 'production-batch-03').status_code, 200)
        self.assertEqual(self.row(self.a)['carry_limit'], 4)
        for _ in range(2):
            self.assertEqual(self.pay(5, 'pos-transaction-02').status_code, 200)

        batches = self.snapshot()['carry_batches']
        self.assertEqual(sorted((b['produced_on'], b['sell_by'], b['quantity'], b['sold'], b['remaining'])
                                for b in batches),
                         [('2026-12-31', '2027-01-02', 3, 3, 0), ('2027-01-01', '2027-01-03', 4, 2, 2)])
        item = self.row(self.a)
        self.assertEqual((item['today_sold'], item['today_remaining'], item['carry_limit']), (0, 3, 2))
        self.assertEqual(self.pay(3, 'pos-transaction-03').status_code, 200)
        item = self.row(self.a)
        self.assertEqual((item['today_sold'], item['today_remaining'], item['carry_limit']), (1, 2, 0))
        self.assertEqual(item['remaining'], 2)
        self.assertIn(self.close(2, carry_out=1).status_code, (409, 422))
        self.assertFalse(self.snapshot()['closed'])
        self.assertEqual(self.close(2).status_code, 200)
        self.assertEqual(self.snapshot()['totals']['discarded'], 2)

    def test_different_loaves_have_separate_balances_and_deadlines(self):
        a, b = self.a['id'], self.b['id']
        # Only the temporary store's display names change. Keep catalog IDs intact.
        with self.client.app.state.store.connect() as db:
            db.executemany('UPDATE products SET name=? WHERE id=?', [('우유식빵', a), ('통밀식빵', b)])
        self.assertIsNone(self.row(self.a)['today_remaining'])
        self.assertIn(self.produce(2, sell_by='2026-12-30').status_code, (409, 422))
        items = [dict(product_id=a, quantity=2, sell_by='2027-01-01'),
                 dict(product_id=b, quantity=3, sell_by='2027-01-02')]
        self.assertEqual(self.produce(2, items=items).status_code, 200)
        extra = dict(product_id=b, remaining=3, donated=0, carry_out=3)
        self.assertEqual(self.close(2, carry_out=2, extra_items=[extra]).status_code, 200)

        self.clock.now.return_value += timedelta(minutes=3)
        self.assertEqual(self.pay(3).status_code, 409)
        self.assertEqual(self.pay(1, 'pos-transaction-02').status_code, 200)
        batches = {batch['product_id']: batch for batch in self.snapshot()['carry_batches']}
        self.assertEqual((batches[a]['name'], batches[a]['sold'], batches[a]['remaining']), ('우유식빵', 1, 1))
        self.assertEqual((batches[b]['name'], batches[b]['sold'], batches[b]['remaining']), ('통밀식빵', 0, 3))
        self.assertEqual(self.row(self.a)['carry_limit'], 0)
        self.assertEqual(self.row(self.b)['carry_limit'], 3)
        self.day = '2027-01-01'
        self.assertIn(self.close(1, carry_out=1, extra_items=[extra]).status_code, (409, 422))
        self.assertEqual(self.close(1, extra_items=[extra]).status_code, 200)
        self.clock.now.return_value += timedelta(days=1)
        self.assertEqual([batch['product_id'] for batch in self.snapshot()['carry_batches']], [b])

    def test_reject_invalid_batches_atomically(self):
        for quantity in (True, 0, -1, 1.5):
            self.assertEqual(self.produce(quantity).status_code, 422)
        valid = dict(product_id=self.a['id'], quantity=5)
        for invalid in (valid, dict(product_id=999999, quantity=1)):
            self.assertIn(self.produce(5, items=[valid, invalid]).status_code, (404, 409, 422))
        self.assertIn(self.produce(5, date='2026-12-30').status_code, (409, 422))
        self.assertFalse(self.row(self.a)['tracked'])
        self.assertEqual(self.snapshot()['totals']['produced'], 0)
