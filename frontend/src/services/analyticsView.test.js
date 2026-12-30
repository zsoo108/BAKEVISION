import assert from 'node:assert/strict';
import test from 'node:test';
import {dailySalesPoints, dailyWindow, recentSalesPeriod, salesPeriodError, seoulToday} from './analyticsView.js';

test('quick periods include today and respect Seoul midnight across a year boundary', () => {
  const before = seoulToday(Date.parse('2026-12-31T14:59:59Z'));
  const after = seoulToday(Date.parse('2026-12-31T15:00:00Z'));
  assert.deepEqual(recentSalesPeriod(before, 1), {start: '2026-12-31', end: '2026-12-31'});
  assert.deepEqual(recentSalesPeriod(after, 7), {start: '2026-12-26', end: '2027-01-01'});
  assert.deepEqual(recentSalesPeriod('2026-11-26', 30), {start: '2026-10-28', end: '2026-11-26'});
});

test('custom periods reject reversed, missing, malformed and impossible dates', () => {
  assert.equal(salesPeriodError({start: '2024-02-29', end: '2024-02-29'}), '');
  assert.match(salesPeriodError({start: '2026-11-27', end: '2026-11-26'}), /늦을 수 없습니다/);
  assert.match(salesPeriodError({start: '', end: '2026-11-26'}), /모두 선택/);
  for (const start of ['2026-2-01', '2026-02-29', '2026-13-01', '0000-01-01', '10000-01-01']) {
    assert.match(salesPeriodError({start, end: '2026-11-26'}), /올바른 날짜/);
  }
  assert.match(salesPeriodError({start: '', end: '2026-11-26'}, true), /올바른 날짜/);
});

test('daily windows cover a selected period across month boundaries without overlap', () => {
  const latest = dailyWindow('2026-10-30', '2026-11-15', 0);
  assert.equal(latest.dates.length, 14);
  assert.equal(latest.start, '2026-11-02');
  assert.equal(latest.end, '2026-11-15');
  assert.equal(latest.hasEarlier, true);
  const earlier = dailyWindow('2026-10-30', '2026-11-15', 1);
  assert.deepEqual(earlier.dates, ['2026-10-30', '2026-10-31', '2026-11-01']);
  assert.equal(earlier.hasEarlier, false);
});

test('daily points distinguish completed orders, zero inside the record range and missing outside it', () => {
  const dates = ['2026-11-01', '2026-11-02', '2026-11-03', '2026-11-04'];
  const result = dailySalesPoints(dates, [{date: dates[1], revenue: 29500}], {
    coverage: {first_date: dates[1], last_date: dates[3]},
    days: [{date: dates[1], quantity_sold: 8, order_count: 2}, {date: dates[3], quantity_sold: 1, order_count: 1}],
  });
  assert.deepEqual(result.map(({revenue, quantity, orders}) => [revenue, quantity, orders]),
    [[null, null, null], [29500, 8, 2], [0, 0, 0], [null, 1, 1]]);
});
