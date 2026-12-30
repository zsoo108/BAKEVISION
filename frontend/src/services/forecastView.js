export const weeklyColors = ['#E66B65', '#F2A65A', '#9EAFBF'];

export function salesDates(asOf) {
  return Array.from({length:7}, (_, index) => {
    const date = new Date(asOf+'T00:00:00Z');
    date.setUTCDate(date.getUTCDate() - 6 + index);
    return date.toISOString().slice(0,10);
  });
}

export function salesPoints(dates, {days, coverage}, selected) {
  const byDate = new Map(days.map(day => [day.date, day]));
  return dates.map(date => {
    if (!coverage.first_date || date < coverage.first_date || date > coverage.last_date) {
      return {date, value:null, orderCount:null};
    }
    const day = byDate.get(date);
    const quantity = selected === '' ? day?.quantity_sold
      : day?.products.find(product => String(product.product_id) === selected)?.quantity_sold;
    return {date, value:quantity ?? 0, orderCount:day?.order_count ?? 0};
  });
}

export function weeklyBarColors(points) {
  const ranked = points.filter(point => Number.isFinite(point.value)).sort((a, b) => b.value - a.value || a.date.localeCompare(b.date));
  return points.map(point => weeklyColors[point === ranked[0] ? 0 : point === ranked[1] ? 1 : 2]);
}

const seoulDate = new Intl.DateTimeFormat('sv-SE', {timeZone: 'Asia/Seoul'});
export const tomorrowKst = (now = Date.now()) => seoulDate.format(now + 86_400_000);

const changeRate = (baseline, difference) => baseline > 0 ? difference / baseline : null;
const isQuantity = quantity => Number.isSafeInteger(quantity) && quantity >= 0;

export function summarizeSalesForecast(products) {
  if (!Array.isArray(products) || products.length === 0) return null;
  const classIds = new Set();
  const rows = [];
  let baseline = 0;
  let weather = 0;
  for (const product of products) {
    if (!product || !Number.isInteger(product.class_id) || classIds.has(product.class_id)
        || typeof product.product_name !== 'string' || !isQuantity(product.base) || !isQuantity(product.adjusted)) {
      return null;
    }
    const {class_id: classId, product_name: name, base, adjusted} = product;
    const difference = adjusted - base;
    rows.push({classId, name, baseline: base, weather: adjusted, difference, changeRate: changeRate(base, difference)});
    classIds.add(classId);
    baseline += base;
    weather += adjusted;
  }
  const difference = weather - baseline;
  return {rows, baseline, weather, difference, changeRate: changeRate(baseline, difference)};
}
