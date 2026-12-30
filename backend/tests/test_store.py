import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from backend.database.store import Store, DomainError, SEOUL
from backend.catalog import ACTIVE_CLASSES


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.store = Store(Path(self.temp.name) / 'test.sqlite3')
        self.store.initialize()
        self.products = self.store.products()
        self.pid = self.products[0]['id']
        self.items = [dict(product_id=self.pid, quantity=2)]
        self.amount = self.products[0]['price'] * 2

    def tearDown(self):
        self.temp.cleanup()

    def pay(self, key='transaction-test-0001'):
        return self.store.create_order(key, self.items, self.amount)

    def test_empty_state_and_csv_mapping(self):
        self.assertEqual([p['class_id'] for p in self.products], sorted(ACTIVE_CLASSES))
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM products').fetchone()[0], 20)
        self.assertNotEqual(self.products[0]['id'], self.products[0]['class_id'])
        self.assertEqual(self.store.orders()['total'], 0)
        self.assertEqual(self.store.analytics()[0]['total_revenue'], 0)
        self.assertEqual(self.store.forecast_status()['status'], 'insufficient_data')

    def test_atomic_payment_snapshot_and_analytics(self):
        quote = self.store.quote(self.items)
        self.assertEqual(quote['total_amount'], self.amount)
        self.assertEqual(self.store.orders()['total'], 0)
        order = self.pay()
        with self.store.connect() as db:
            db.execute('UPDATE products SET price=9999 WHERE id=?', (self.pid,))
        self.assertEqual(self.store.order(order['id'])['total_amount'], self.amount)
        self.assertEqual(self.store.order(order['id'])['items'][0]['unit_price'], self.amount//2)
        summary, products = self.store.analytics()
        self.assertEqual(summary['total_revenue'], self.amount)
        self.assertEqual(summary['total_quantity'], 2)
        self.assertEqual(sum(x['revenue'] for x in summary['daily']), self.amount)
        self.assertEqual(sum(x['quantity'] for x in summary['hourly']), 2)
        self.assertEqual(products['top5'][0]['quantity'], 2)

    def test_today_revenue_uses_seoul_midnight_through_now_independent_of_period(self):
        with patch('backend.database.store.datetime', wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 11, 19, 23, 59, 59, 999999, tzinfo=SEOUL)
            self.pay('transaction-yesterday')
            clock.now.return_value = datetime(2026, 11, 20, tzinfo=SEOUL)
            self.assertEqual(self.store.analytics()[0]['today_revenue'], 0)
            self.pay('transaction-midnight')
            self.assertEqual(self.store.analytics()[0]['today_revenue'], self.amount)
            clock.now.return_value = datetime(2026, 11, 20, 11, 0, 0, 2, tzinfo=SEOUL)
            self.pay('transaction-future')
            with self.store.connect() as db:
                db.execute('PRAGMA ignore_check_constraints=ON')
                db.executemany(
                    'INSERT INTO orders(idempotency_key,request_hash,status,created_at,total_amount,total_quantity) VALUES(?,?,?,?,?,?)',
                    [(f'transaction-{status}', 'fixture', status, '2026-11-20T01:00:00+09:00', 999, 1)
                     for status in ('cancelled', 'pending')],
                )
            clock.now.return_value = datetime(2026, 11, 20, 11, 0, 0, 1, tzinfo=SEOUL)
            summary, _ = self.store.analytics(start='2026-11-19', end='2026-11-19')
            self.assertEqual(summary['today_revenue'], self.amount)
            self.assertEqual(summary['total_revenue'], self.amount)
            self.pay('transaction-now')
            self.assertEqual(self.store.analytics()[0]['today_revenue'], 2*self.amount)

    def test_concurrent_retries_only_create_one_order(self):
        with ThreadPoolExecutor(max_workers=5) as pool:
            orders = list(pool.map(lambda _: self.pay(), range(10)))
        self.assertEqual(len({o['id'] for o in orders}), 1)
        self.assertEqual(self.store.orders()['total'], 1)
        with self.assertRaises(DomainError) as ctx:
            self.store.create_order('transaction-test-0001', [dict(product_id=self.pid, quantity=1)], self.amount//2)
        self.assertEqual(ctx.exception.code, 'idempotency_conflict')

    def test_invalid_cart_and_price_change_never_persist(self):
        for items in [[], [dict(product_id=9999,quantity=1)], [dict(product_id=self.pid,quantity=0)], [dict(product_id=self.pid,quantity=True)], self.items*2]:
            with self.assertRaises(DomainError):
                self.store.create_order('invalid-transaction-01',items,self.amount)
        with self.assertRaises(DomainError) as ctx:
            self.store.create_order('invalid-price-transaction',self.items,0)
        self.assertEqual(ctx.exception.code,'price_changed')
        self.assertEqual(self.store.orders()['total'],0)
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM order_items').fetchone()[0],0)

    def test_period_pagination_and_restart(self):
        self.pay('transaction-first-01')
        self.pay('transaction-second-02')
        self.assertEqual(len(self.store.orders(limit=1,offset=1)['orders']),1)
        self.assertEqual(self.store.orders(start='2099-01-01')['total'],0)
        self.assertEqual(self.store.analytics(end='2000-01-01')[0]['order_count'],0)
        self.store.initialize()
        self.assertEqual(self.store.orders()['total'],2)


if __name__ == '__main__':
    unittest.main()
