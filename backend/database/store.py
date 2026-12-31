"""SQLite persistence. Importing this module does not create a database."""
import csv
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from backend.catalog import ACTIVE_CLASSES
from backend.database import inventory
from backend.database.errors import DomainError

ROOT = Path(__file__).resolve().parents[2]
SEOUL = timezone(timedelta(hours=9))


class Store:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys=ON')
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY, class_id INTEGER UNIQUE NOT NULL,
                    name TEXT NOT NULL, price INTEGER NOT NULL CHECK(price>=0));
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL,
                    request_hash TEXT NOT NULL, status TEXT NOT NULL CHECK(status='paid_simulated'),
                    created_at TEXT NOT NULL, total_amount INTEGER NOT NULL CHECK(total_amount>=0),
                    total_quantity INTEGER NOT NULL CHECK(total_quantity>0));
                CREATE TABLE IF NOT EXISTS order_items (
                    id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders(id),
                    product_id INTEGER NOT NULL REFERENCES products(id), name TEXT NOT NULL,
                    unit_price INTEGER NOT NULL CHECK(unit_price>=0),
                    quantity INTEGER NOT NULL CHECK(quantity BETWEEN 1 AND 99),
                    subtotal INTEGER NOT NULL CHECK(subtotal>=0), UNIQUE(order_id,product_id));
                CREATE INDEX IF NOT EXISTS idx_orders_created ON orders(created_at);
            ''')
            with (ROOT / 'products.csv').open(encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(line for line in f if line.strip()):
                    db.execute('INSERT OR IGNORE INTO products(class_id,name,price) VALUES(?,?,?)',
                               (int(row['class_id']), row['name'], int(row['price'])))

            inventory.attach(db, self.path)
            inventory.initialize(db)

    def inventory_state(self, day=None):
        with self.connect() as db:
            inventory.attach(db, self.path)
            db.execute('BEGIN')
            today = datetime.now(SEOUL).date()
            return dict(inventory.snapshot(db, day or today, ACTIVE_CLASSES), today=today.isoformat())

    def change_inventory(self, kind, day, key, items):
        with self.connect() as db:
            inventory.attach(db, self.path)
            db.execute('BEGIN IMMEDIATE')
            now = datetime.now(SEOUL)
            state = inventory.record(db, now, ACTIVE_CLASSES, day, kind, key, items)
            return dict(state, today=now.date().isoformat())

    def products(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT * FROM products ORDER BY class_id')
                    if row['class_id'] in ACTIVE_CLASSES]

    def _quote(self, db, items):
        seen, result = set(), []
        for item in items:
            pid, quantity = item['product_id'], item['quantity']
            if type(pid) is not int or type(quantity) is not int or not 1 <= quantity <= 99:
                raise DomainError(422, 'invalid_item', '상품 ID와 수량을 확인하세요. 수량은 1~99 정수입니다.')
            if pid in seen:
                raise DomainError(422, 'duplicate_product', '같은 상품은 한 행으로 전송하세요.')
            seen.add(pid)
            product = db.execute('SELECT * FROM products WHERE id=?', (pid,)).fetchone()
            if product is None:
                raise DomainError(404, 'product_not_found', '등록되지 않은 상품입니다.')
            if product['class_id'] not in ACTIVE_CLASSES:
                raise DomainError(409, 'product_inactive', '현재 판매하지 않는 상품은 장바구니에 담을 수 없습니다.')
            result.append(dict(product_id=pid, name=product['name'], quantity=quantity,
                               unit_price=product['price'], subtotal=quantity * product['price']))
        return dict(items=result, total_amount=sum(x['subtotal'] for x in result),
                    total_quantity=sum(x['quantity'] for x in result))

    def quote(self, items):
        with self.connect() as db:
            return self._quote(db, items)

    def _order(self, db, order_id):
        row = db.execute('SELECT id,status,created_at,total_amount,total_quantity FROM orders WHERE id=?', (order_id,)).fetchone()
        if row is None:
            raise DomainError(404, 'order_not_found', '주문이 없습니다.')
        order = dict(row)
        order['items'] = [dict(x) for x in db.execute(
            'SELECT product_id,name,unit_price,quantity,subtotal FROM order_items WHERE order_id=? ORDER BY id', (order_id,))]
        return order

    def order(self, order_id):
        with self.connect() as db:
            return self._order(db, order_id)

    def create_order(self, key, items, expected_total):
        if not items:
            raise DomainError(422, 'empty_cart', '장바구니가 비어 있습니다.')
        fingerprint = hashlib.sha256(json.dumps(sorted(items, key=lambda x: x['product_id']), sort_keys=True).encode()).hexdigest()
        with self.connect() as db:
            inventory.attach(db, self.path)
            db.execute('BEGIN IMMEDIATE')
            previous = db.execute('SELECT id,request_hash FROM orders WHERE idempotency_key=?', (key,)).fetchone()
            if previous:
                if previous['request_hash'] != fingerprint:
                    raise DomainError(409, 'idempotency_conflict', '이 요청 키는 다른 장바구니에 사용되었습니다.')
                return self._order(db, previous['id'])
            quote = self._quote(db, items)
            if quote['total_amount'] != expected_total:
                raise DomainError(409, 'price_changed', '상품 가격이 바뀌었습니다. 금액을 다시 확인하세요.')
            now = datetime.now(SEOUL)
            inventory.check_sale(inventory.snapshot(db, now.date(), ACTIVE_CLASSES), quote['items'])
            cursor = db.execute('INSERT INTO orders(idempotency_key,request_hash,status,created_at,total_amount,total_quantity) VALUES(?,?,?,?,?,?)',
                                (key, fingerprint, 'paid_simulated', now.isoformat(), quote['total_amount'], quote['total_quantity']))
            order_id = cursor.lastrowid
            db.executemany('INSERT INTO order_items(order_id,product_id,name,unit_price,quantity,subtotal) VALUES(?,?,?,?,?,?)',
                           [(order_id, x['product_id'], x['name'], x['unit_price'], x['quantity'], x['subtotal']) for x in quote['items']])
            return self._order(db, order_id)

    @staticmethod
    def where(start, end):
        clauses, params = ["status='paid_simulated'"], []
        for value, op in [(start, '>='), (end, '<=')]:
            if value:
                clauses.append(f'substr(created_at,1,10){op}?')
                params.append(str(value))
        return ' AND '.join(clauses), params

    def orders(self, start=None, end=None, limit=50, offset=0):
        where, args = self.where(start, end)
        with self.connect() as db:
            total = db.execute(f'SELECT COUNT(*) FROM orders WHERE {where}', args).fetchone()[0]
            ids = db.execute(f'SELECT id FROM orders WHERE {where} ORDER BY id DESC LIMIT ? OFFSET ?', [*args, limit, offset]).fetchall()
            return dict(orders=[self._order(db, r['id']) for r in ids], total=total, limit=limit, offset=offset)

    def analytics(self, start=None, end=None):
        where, args = self.where(start, end)
        with self.connect() as db:
            summary = dict(db.execute(f'SELECT COALESCE(SUM(total_amount),0) total_revenue, COALESCE(SUM(total_quantity),0) total_quantity, COUNT(*) order_count FROM orders WHERE {where}', args).fetchone())
            summary['daily'] = [dict(r) for r in db.execute(f'SELECT substr(created_at,1,10) date,SUM(total_amount) revenue FROM orders WHERE {where} GROUP BY date ORDER BY date', args)]
            summary['hourly'] = [dict(r) for r in db.execute(f'SELECT substr(created_at,12,2) hour,SUM(total_quantity) quantity FROM orders WHERE {where} GROUP BY hour ORDER BY hour', args)]
            rows = [dict(r) for r in db.execute(f'''SELECT i.product_id,p.name,SUM(i.quantity) quantity,SUM(i.subtotal) revenue
                FROM order_items i JOIN orders ON orders.id=i.order_id JOIN products p ON p.id=i.product_id
                WHERE {where} GROUP BY i.product_id ORDER BY quantity DESC,i.product_id''', args)]
            now = datetime.now(SEOUL)
            midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
            # POS timestamps are stored as Seoul ISO 8601 strings with a +09:00 offset.
            summary['today_revenue'] = db.execute(
                "SELECT COALESCE(SUM(total_amount),0) FROM orders WHERE status='paid_simulated' AND created_at BETWEEN ? AND ?",
                (midnight.isoformat(), now.isoformat()),
            ).fetchone()[0]
            summary['all_time_revenue'] = db.execute("SELECT COALESCE(SUM(total_amount),0) FROM orders WHERE status='paid_simulated'").fetchone()[0]
        return summary, dict(products=rows, top5=rows[:5])

    def sales_history(self, start, end):
        where, args = self.where(start, end)
        with self.connect() as db:
            db.execute('BEGIN')
            coverage = dict(db.execute("""
                SELECT MIN(substr(created_at,1,10)) first_date, MAX(substr(created_at,1,10)) last_date
                FROM orders WHERE status='paid_simulated'
            """).fetchone())
            days = {row['date']: dict(row, products=[]) for row in db.execute(f"""
                SELECT substr(created_at,1,10) date, COUNT(*) order_count, SUM(total_quantity) quantity_sold
                FROM orders WHERE {where} GROUP BY date ORDER BY date
            """, args)}
            for row in db.execute(f"""
                SELECT substr(created_at,1,10) date, i.product_id, p.class_id,
                       p.name product_name, SUM(i.quantity) quantity_sold
                FROM orders JOIN order_items i ON i.order_id=orders.id JOIN products p ON p.id=i.product_id
                WHERE {where} GROUP BY date,i.product_id ORDER BY date,i.product_id
            """, args):
                product = dict(row)
                days[product.pop('date')]['products'].append(product)
        return dict(data_type='pos_orders', coverage=coverage, days=list(days.values()))

    def forecast_status(self):
        with self.connect() as db:
            data = dict(db.execute("SELECT COUNT(*) order_count,COUNT(DISTINCT substr(created_at,1,10)) sales_days,MIN(substr(created_at,1,10)) first_date,MAX(substr(created_at,1,10)) last_date FROM orders WHERE status='paid_simulated'").fetchone())
        return dict(status='insufficient_data', data_type='pos_orders',
                    message='실제 판매 데이터가 부족하여 AI 예측을 제공할 수 없습니다',
                    data=data, models=['LightGBM', 'XGBoost'], target='빵 종류별 다음 날 판매 수량',
                    target_date=(datetime.now(SEOUL).date()+timedelta(days=1)).isoformat(),
                    metrics=['MAE', 'WAPE', '90% Coverage', '평균 예측구간 폭'],
                    requirements=['최소 90일의 영업/관측 상태 검토', '품목별 일별 판매 기록', '품절·휴무·미수집 구분'])
