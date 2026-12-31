"""Read-only sales ledger. Generated items never enter the POS database."""
from collections import Counter
from datetime import date, datetime, timedelta
from random import Random


def generated_orders(products, now):
    first = now.date() - timedelta(days=29)
    catalog = {p['id']: p for p in products}
    popularity = {0: 32, 1: 42, 2: 18, 3: 15, 4: 25, 5: 48, 6: 23, 7: 27,
                  8: 14, 11: 17, 12: 11, 13: 16, 17: 21, 19: 12}
    ids = [p['id'] for p in products]
    weights = [popularity.get(p['class_id'], 10) for p in products]
    for offset in range(30):
        day = first + timedelta(days=offset)
        rng = Random('bakevision-v1-' + day.isoformat())
        orders = rng.randint(95, 124) + (32 if day.weekday() >= 5 else 0)
        hours = rng.choices(range(8, 20), [6, 11, 10, 7, 13, 11, 7, 8, 6, 9, 8, 4], k=orders)
        clock = Random('time-' + day.isoformat())
        for number, hour in enumerate(hours, 1):
            size = rng.choice([1, 2, 2, 3, 3, 4, 5])
            counts = Counter(rng.choices(ids, weights, k=size))
            stamp = datetime(day.year, day.month, day.day, hour, clock.randrange(60),
                             clock.randrange(60), tzinfo=now.tzinfo)
            if stamp > now:
                continue
            items = [dict(product_id=pid, name=catalog[pid]['name'], quantity=qty,
                          unit_price=catalog[pid]['price'], subtotal=qty*catalog[pid]['price'])
                     for pid, qty in counts.items()]
            yield dict(id=f'{day:%Y%m%d}-{number:03}', status='generated', created_at=stamp.isoformat(),
                       total_amount=sum(i['subtotal'] for i in items), total_quantity=size, items=items)


def ledger(store, now, start, end):
    with store.connect() as db:
        rows = db.execute("""
            SELECT id FROM orders WHERE status='paid_simulated' AND created_at >= ?
            AND created_at <= ? ORDER BY id DESC
        """, (start.isoformat(), min(now.isoformat(), end.isoformat()+'T23:59:59.999999+09:00')))
        orders = [store._order(db, r['id']) for r in rows]
    orders.extend(o for o in generated_orders(store.products(), now)
                  if start.isoformat() <= o['created_at'][:10] <= end.isoformat())
    return orders


def month_demo(store, now, start=None, end=None, *, include_daily_hours=False):
    today = now.date()
    first = today - timedelta(days=29)
    start, end = start or first, end or today
    days, hourly, totals, amounts, names = {}, Counter(), Counter(), Counter(), {}
    today_revenue = month_revenue = 0
    month_start = today.replace(day=1)
    for order in ledger(store, now, min(start, month_start), today):
        stamp = order['created_at']
        day = date.fromisoformat(stamp[:10])
        if day == today:
            today_revenue += order['total_amount']
        if day >= month_start:
            month_revenue += order['total_amount']
        if not start <= day <= end:
            continue
        entry = days.setdefault(stamp[:10], dict(date=stamp[:10], revenue=0, order_count=0,
                                                 quantity_sold=0, quantities=Counter()))
        entry['order_count'] += 1
        entry['revenue'] += order['total_amount']
        entry['quantity_sold'] += order['total_quantity']
        hour = int(stamp[11:13])
        hourly[hour] += order['total_quantity']
        if include_daily_hours:
            entry.setdefault('hourly', Counter())[hour] += order['total_quantity']
        for item in order['items']:
            pid, qty = item['product_id'], item['quantity']
            entry['quantities'][pid] += qty
            names[pid] = item['name']
            totals[pid] += qty
            amounts[pid] += item['subtotal']

    days = [days[key] for key in sorted(days)]
    ranking = [dict(product_id=pid, name=names[pid], quantity=qty, revenue=amounts[pid])
               for pid, qty in totals.items()]
    summary = dict(total_revenue=sum(d['revenue'] for d in days), total_quantity=totals.total(),
                   order_count=sum(d['order_count'] for d in days), today_revenue=today_revenue,
                   month_revenue=month_revenue, daily=days,
                   hourly=[dict(hour=h, quantity=q) for h, q in sorted(hourly.items())])
    return dict(data_type='pos_with_synthetic', summary=summary, products=ranking,
                coverage=dict(first_date=first.isoformat(), last_date=today.isoformat()))


def hourly_forecast(days, target, total):
    """Apportion the final forecast by units sold on the four matching weekdays."""
    dates = {(target - timedelta(weeks=i)).isoformat() for i in range(1, 5)}
    weights = Counter()
    for day in days:
        if day['date'] in dates:
            if not day.get('hourly'):
                return []
            weights.update(day['hourly'])
            dates.remove(day['date'])
    sold = weights.total()
    if dates or sold <= 0:
        return []

    # Integer largest remainders keep the sum exact. Earlier hours break ties.
    parts = {hour: divmod(total * units, sold) for hour, units in weights.items()}
    extra = total - sum(q for q, _ in parts.values())
    priority = sorted(parts, key=lambda hour: (-parts[hour][1], hour))
    round_up = set(priority[:extra])
    return [dict(hour=h, quantity=parts[h][0] + int(h in round_up)) for h in sorted(parts)]


def month_forecast(store, now, model, weather_rows=()):
    weather_by_class = {row["class_id"]: row for row in weather_rows}
    today = now.date()
    data = month_demo(store, now, include_daily_hours=True)
    days = data['summary']['daily']
    if not days or days[-1]['date'] != today.isoformat():
        # Before opening there are no completed sales yet today.
        days.append(dict(date=today.isoformat(), quantities=Counter()))
    products = store.products()
    tomorrow = today + timedelta(days=1)
    peers = [d for d in days if date.fromisoformat(d['date']).weekday() == tomorrow.weekday()]
    predictions = model.predict_history(days, products, today)
    totals = {p['product_id']: p['quantity'] for p in data['products']}
    rows = []
    for p in products:
        pid = p['id']
        if pid in predictions:
            expected = predictions[pid]['quantity']
            method = model.bundle['name']
        else:
            expected = (sum(d['quantities'][pid] for d in peers) + len(peers)//2) // len(peers)
            method = 'weekday_mean'
        before_weather = expected
        adjustment = weather_by_class.get(p['class_id'])
        applied = bool(adjustment and adjustment['base'] > 0 and pid in predictions)
        if applied:
            # Use the weather model's relative change, not its independent volume.
            expected = (expected * adjustment['adjusted'] + adjustment['base']//2) // adjustment['base']
        average = round(totals.get(pid, 0) / len(days), 1)
        def sales_series(period):
            return [dict(date=d['date'], quantity=d['quantities'].get(pid, 0)) for d in period]

        evidence = dict(before_weather=before_weather, weather_change=expected-before_weather,
                        all_days_estimate=predictions.get(pid, {}).get('all_days_estimate'),
                        recent=sales_series(days[-14:]), weekdays=sales_series(peers))
        rows.append(dict(product_id=pid, class_id=p['class_id'], name=p['name'], quantity=expected,
                         revenue=expected*p['price'], evidence=evidence,
                         average=average, difference=round(expected-average, 1), weather_applied=applied,
                         method=method, total=totals.get(pid, 0)))
    return dict(data_type=data['data_type'], coverage=data['coverage'],
                target_date=tomorrow.isoformat(), products=rows,
                hourly=hourly_forecast(days, tomorrow, sum(row['quantity'] for row in rows)))
