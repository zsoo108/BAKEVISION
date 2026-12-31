"""Daily bread inventory. Only the POS orders table contributes to sold units."""
import json
from collections import defaultdict

from backend.database.errors import DomainError


def attach(db, path):
    # Keep the existing POS schema intact. Lock both files in the same order
    # for checkout, production and closing. Each operation writes only one file.
    db.execute('ATTACH DATABASE ? AS stock', (str(path) + '.inventory.sqlite3',))


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS stock.changes (
            request_key TEXT PRIMARY KEY, day TEXT NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('production', 'close')),
            created_at TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE UNIQUE INDEX IF NOT EXISTS stock.one_close_per_day
            ON changes(day) WHERE kind='close';
        CREATE TABLE IF NOT EXISTS stock.production (
            day TEXT NOT NULL, product_id INTEGER NOT NULL,
            request_key TEXT NOT NULL REFERENCES changes(request_key),
            quantity INTEGER NOT NULL CHECK(quantity > 0),
            PRIMARY KEY(day, product_id, request_key));
        CREATE TABLE IF NOT EXISTS stock.closing (
            day TEXT NOT NULL, product_id INTEGER NOT NULL,
            discarded INTEGER NOT NULL CHECK(discarded >= 0),
            donated INTEGER NOT NULL CHECK(donated >= 0),
            carry_out INTEGER NOT NULL CHECK(carry_out >= 0),
            PRIMARY KEY(day, product_id));
    """)


def _lots_for_day(db, day):
    """Recover original production dates without changing the POS or stock schema."""
    lots = defaultdict(list)
    previous = db.execute("""
        SELECT payload FROM stock.changes WHERE day=date(?,'-1 day') AND kind='close'
    """, (day,)).fetchone()
    if previous:
        saved = json.loads(previous['payload'])
        if isinstance(saved, dict):
            for lot in saved['carry_batches']:
                lots[lot['product_id']].append(lot)
        else:
            # Older closings have quantities but no dates. Never invent a new shelf life.
            for item in saved:
                if item['carry_out']:
                    pid = item['product_id']
                    lots[pid].append(dict(product_id=pid, produced_on=None, sell_by=None,
                                          quantity=item['carry_out']))
    changes = db.execute("""
        SELECT payload FROM stock.changes
        WHERE request_key IN (SELECT request_key FROM stock.production WHERE day=?)
        ORDER BY rowid
    """, (day,))
    for change in changes:
        for item in json.loads(change['payload']):
            pid = item['product_id']
            lots[pid].append(dict(product_id=pid, produced_on=day,
                                  sell_by=item.get('sell_by') or day, quantity=item['quantity']))
    return lots


def _split_sales(row, lots, day, closed):
    """Allocate the product's sales once in production order, before any closing."""
    unsplit = row['sold']
    carry = []
    for lot in lots:
        sold = min(lot['quantity'], unsplit)
        unsplit -= sold
        lot['left'] = lot['quantity'] - sold
        if lot['produced_on'] != day:
            carry.append(dict(product_id=row['product_id'], name=row['name'], class_id=row['class_id'],
                              produced_on=lot['produced_on'], sell_by=lot['sell_by'],
                              quantity=lot['quantity'], sold=sold, remaining=0 if closed else lot['left']))
    row['today_sold'] = row['sold'] - sum(lot['sold'] for lot in carry)
    row['today_remaining'] = (0 if closed else row['produced'] - row['today_sold']) if row['produced'] else None
    row['carry_limit'] = 0 if closed else sum(lot['left'] for lot in lots if (lot['sell_by'] or '') > day)
    return carry


def _select_carry(lots, quantity, day):
    # Keep the newest eligible units. Restore FIFO order for tomorrow's sales.
    saved = []
    for lot in reversed(lots):
        if not quantity:
            break
        if not lot['left'] or (lot['sell_by'] or '') <= day:
            continue
        take = min(lot['left'], quantity)
        saved.append(dict(product_id=lot['product_id'], produced_on=lot['produced_on'],
                          sell_by=lot['sell_by'], quantity=take))
        quantity -= take
    if quantity:
        raise DomainError(422, 'carry_expired', '판매 기한이 내일 이후인 수량만 이월할 수 있습니다.')
    return list(reversed(saved))


def snapshot(db, day, active, *, lots=None):
    day = day.isoformat()
    if lots is None:
        lots = _lots_for_day(db, day)
    closing = db.execute(
        "SELECT created_at FROM stock.changes WHERE day=? AND kind='close'", (day,)
    ).fetchone()
    rows = db.execute("""
        WITH batches AS (
            SELECT product_id, SUM(quantity) AS produced
            FROM stock.production WHERE day=:day GROUP BY product_id
        ), sales AS (
            SELECT i.product_id, SUM(i.quantity) AS sold, MAX(o.created_at) AS last_sale
            FROM main.orders o JOIN main.order_items i ON i.order_id=o.id
            WHERE o.status='paid_simulated' AND o.created_at >= :day
              AND o.created_at < :day || 'T24'
            GROUP BY i.product_id
        )
        SELECT p.id product_id, p.name, p.class_id, COALESCE(b.produced,0) produced,
               COALESCE(y.carry_out,0) carry_in, COALESCE(s.sold,0) sold, s.last_sale,
               COALESCE(c.discarded,0) discarded, COALESCE(c.donated,0) donated,
               COALESCE(c.carry_out,0) carry_out
        FROM main.products p
        LEFT JOIN batches b ON b.product_id=p.id
        LEFT JOIN sales s ON s.product_id=p.id
        LEFT JOIN stock.closing y ON y.product_id=p.id AND y.day=date(:day,'-1 day')
        LEFT JOIN stock.closing c ON c.product_id=p.id AND c.day=:day
        ORDER BY p.class_id
    """, {'day': day})
    items, carry_batches = [], []
    for row in rows:
        if row['class_id'] not in active:
            continue
        item = dict(row)
        available = item['produced'] + item['carry_in']
        left = available - item['sold']
        last_sale = item.pop('last_sale')
        item.update(tracked=available > 0, remaining=(0 if closing else left) if available else None,
                    sold_out_at=last_sale if available and left == 0 else None)
        carry_batches.extend(_split_sales(item, lots[item['product_id']], day, bool(closing)))
        items.append(item)
    carry_batches.sort(key=lambda lot: (lot['produced_on'] or '', lot['class_id']))
    totals = {field: sum(item[field] or 0 for item in items)
              for field in ('produced', 'carry_in', 'sold', 'remaining', 'discarded', 'donated', 'carry_out')}
    supply = totals['produced'] + totals['carry_in']
    totals['discard_rate'] = round(100 * totals['discarded'] / supply, 1) if supply else 0
    return dict(date=day, closed=bool(closing), closed_at=closing[0] if closing else None,
                items=items, totals=totals, carry_batches=carry_batches)


def require_open(state):
    if state['closed']:
        raise DomainError(409, 'inventory_closed', '오늘은 마감이 끝나 생산 등록과 결제를 할 수 없습니다.')


def check_sale(state, items):
    require_open(state)
    by_id = {row['product_id']: row for row in state['items']}
    for item in items:
        row = by_id[item['product_id']]
        if row['tracked'] and item['quantity'] > row['remaining']:
            raise DomainError(409, 'insufficient_stock',
                              f"{row['name']} 재고가 {row['remaining']}개 남았습니다. 결제 수량을 확인하세요.")


def record(db, now, active, day, kind, key, items):
    previous = db.execute(
        'SELECT day,kind,payload FROM stock.changes WHERE request_key=?', (key,)
    ).fetchone()
    ordered = sorted(items, key=lambda item: item['product_id'])
    if previous:
        saved = json.loads(previous['payload'])
        original = saved['items'] if isinstance(saved, dict) else saved
        if (previous['day'], previous['kind'], original) != (day.isoformat(), kind, ordered):
            raise DomainError(409, 'idempotency_conflict', '다른 재고 처리에 사용한 요청입니다.')
        return snapshot(db, day, active)
    if day != now.date():
        raise DomainError(409, 'inventory_date', '오늘 날짜로 새로고침한 뒤 다시 시도하세요.')
    lots = _lots_for_day(db, day.isoformat())
    state = snapshot(db, day, active, lots=lots)
    require_open(state)
    catalog = {row['product_id']: row for row in state['items']}
    submitted = {item['product_id']: item for item in items}
    if not items or len(items) != len(submitted) or submitted.keys() - catalog.keys():
        raise DomainError(422, 'invalid_product', '등록할 품목이나 중복 항목을 확인하세요.')
    payload = ordered
    if kind == 'close':
        actual = {pid: row['remaining'] for pid, row in catalog.items() if row['tracked']}
        if {pid: item['remaining'] for pid, item in submitted.items()} != actual:
            raise DomainError(409, 'inventory_changed', '재고가 바뀌었습니다. 최신 수량을 확인하고 다시 마감하세요.')
        allocations = []
        for pid, item in submitted.items():
            if item['donated'] + item['carry_out'] > actual[pid]:
                raise DomainError(422, 'invalid_allocation', '기부와 이월 합계가 남은 수량보다 많습니다.')
            allocations.extend(_select_carry(lots[pid], item['carry_out'], day.isoformat()))
        payload = dict(items=ordered, carry_batches=allocations)
    db.execute('INSERT INTO stock.changes(request_key,day,kind,created_at,payload) VALUES(?,?,?,?,?)',
               (key, day.isoformat(), kind, now.isoformat(), json.dumps(payload, sort_keys=True)))
    if kind == 'production':
        for pid, item in submitted.items():
            row = catalog[pid]
            if (item.get('sell_by') or day.isoformat()) < day.isoformat():
                raise DomainError(422, 'invalid_sell_by', '판매 기한은 생산일보다 빠를 수 없습니다.')
            if not row['tracked'] and item['quantity'] < row['sold']:
                raise DomainError(409, 'below_sales',
                                  f"{row['name']}은 오늘 이미 {row['sold']}개 판매됐습니다. 판매분도 포함해 입력하세요.")
            db.execute('INSERT INTO stock.production(day,product_id,request_key,quantity) VALUES(?,?,?,?)',
                       (day.isoformat(), pid, key, item['quantity']))
    else:
        for pid, item in submitted.items():
            waste = actual[pid] - item['donated'] - item['carry_out']
            db.execute('INSERT INTO stock.closing(day,product_id,discarded,donated,carry_out) VALUES(?,?,?,?,?)',
                       (day.isoformat(), pid, waste, item['donated'], item['carry_out']))
    return snapshot(db, day, active)
