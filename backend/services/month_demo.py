"""Deterministic synthetic baskets. Never create POS orders."""
from collections import Counter
from datetime import timedelta
from random import Random


def month_demo(products, today, start=None, end=None):
    first = today - timedelta(days=29)
    tomorrow = today + timedelta(days=1)
    start, end = start or first, end or today
    days, hourly, totals, peers = [], Counter(), Counter(), []
    month_revenue = 0
    popularity = {0: 32, 1: 42, 2: 18, 3: 15, 4: 25, 5: 48, 6: 23, 7: 27,
                  8: 14, 11: 17, 12: 11, 13: 16, 17: 21, 19: 12}
    ids = [p['id'] for p in products]
    weights = [popularity.get(p['class_id'], 10) for p in products]
    for offset in range(30):
        day = first + timedelta(days=offset)
        rng = Random('bakevision-v1-' + day.isoformat())
        orders = rng.randint(95, 124) + (32 if day.weekday() >= 5 else 0)
        hours = rng.choices(range(8, 20), [6, 11, 10, 7, 13, 11, 7, 8, 6, 9, 8, 4], k=orders)
        counts = Counter()
        selected = start <= day <= end
        for hour in hours:
            size = rng.choice([1, 2, 2, 3, 3, 4, 5])
            counts.update(rng.choices(ids, weights, k=size))
            if selected:
                hourly[hour] += size
        revenue = sum(counts[p['id']] * p['price'] for p in products)
        if day.month == today.month:
            month_revenue += revenue
        if day.weekday() == tomorrow.weekday():
            peers.append(counts)
        if selected:
            totals.update(counts)
            days.append(dict(date=day.isoformat(), revenue=revenue, order_count=orders,
                             quantity_sold=counts.total(), quantities=dict(counts)))

    ranking, forecast = [], []
    for p in products:
        pid = p['id']
        qty = totals[pid]
        if qty:
            ranking.append(dict(product_id=pid, name=p['name'], quantity=qty, revenue=qty*p['price']))
        expected = (sum(c[pid] for c in peers) + len(peers)//2) // len(peers)
        forecast.append(dict(product_id=pid, name=p['name'], quantity=expected, revenue=expected*p['price']))
    summary = dict(total_revenue=sum(d['revenue'] for d in days), total_quantity=totals.total(),
                   order_count=sum(d['order_count'] for d in days), today_revenue=revenue,
                   month_revenue=month_revenue, daily=days,
                   hourly=[dict(hour=h, quantity=q) for h, q in sorted(hourly.items())])
    return dict(data_type='synthetic_30d', summary=summary, products=ranking,
                coverage=dict(first_date=first.isoformat(), last_date=today.isoformat()),
                forecast=dict(target_date=tomorrow.isoformat(), sample_days=len(peers), products=forecast))
