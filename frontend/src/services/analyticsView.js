const dayLength = 86_400_000;
const seoulDate = new Intl.DateTimeFormat('sv-SE', {timeZone: 'Asia/Seoul'});
const dayNumber = date => Date.parse(`${date}T00:00:00Z`) / dayLength;
const isoDate = day => new Date(day * dayLength).toISOString().slice(0, 10);

export const seoulToday = (now = Date.now()) => seoulDate.format(now);

export function recentSalesPeriod(end, days) {
  return {start: isoDate(dayNumber(end) - days + 1), end};
}

function isCalendarDate(date) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || date.startsWith('0000')) return false;
  const day = dayNumber(date);
  return Number.isFinite(day) && isoDate(day) === date;
}

export function salesPeriodError({start, end}, hasBadInput = false) {
  if (hasBadInput || (start && !isCalendarDate(start)) || (end && !isCalendarDate(end))) {
    return '올바른 날짜를 입력해 주세요.';
  }
  if (!start || !end) return '시작일과 종료일을 모두 선택해 주세요.';
  return start > end ? '시작일은 종료일보다 늦을 수 없습니다.' : '';
}

export function dailyWindow(start, end, page, chartDays = 14) {
  const first = dayNumber(start);
  const last = dayNumber(end) - page * chartDays;
  const left = Math.max(first, last - chartDays + 1);
  return {
    start: isoDate(left),
    end: isoDate(last),
    dates: Array.from({length: last - left + 1}, (_, index) => isoDate(left + index)),
    hasEarlier: left > first,
  };
}

export function dailySalesPoints(dates, revenueRows, history) {
  const revenueByDate = new Map(revenueRows.map(row => [row.date, row.revenue]));
  const salesByDate = new Map(history.days.map(row => [row.date, row]));
  const {first_date: first, last_date: last} = history.coverage;

  return dates.map(date => {
    const sales = salesByDate.get(date);
    if (sales) return {date, revenue: revenueByDate.get(date) ?? null, quantity: sales.quantity_sold, orders: sales.order_count};
    const empty = first && date >= first && date <= last && !revenueByDate.has(date);
    const value = empty ? 0 : null;
    return {date, revenue: value, quantity: value, orders: value};
  });
}

// Shared with the table CSS so the last order always fits inside the list.
export const ORDER_HEADER = 32;
export const ORDER_ROW = 36;

export function orderPageSize(height) {
  return Math.max(1, Math.min(100, Math.floor((height - ORDER_HEADER) / ORDER_ROW)));
}

export function orderPage(anchor, size, total) {
  if (!size) return {page:0, offset:0, pages:0};
  const pages = Math.ceil(total / size);
  const page = Math.max(0, Math.min(Math.floor(anchor / size), pages - 1));
  return {page, offset:page * size, pages};
}
