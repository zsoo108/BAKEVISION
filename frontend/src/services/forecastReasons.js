const fmt = new Intl.NumberFormat('ko-KR', {maximumFractionDigits: 2});
const average = days => days.reduce((sum, d) => sum + d.quantity, 0) / days.length;
const qty = n => fmt.format(n) + '개';

export function explainForecast(row, weekday, sky) {
  const {recent, weekdays, all_days_estimate, before_weather, weather_change} = row.evidence;
  const explanations = [];
  const mean = average(weekdays);
  const values = weekdays.map(d => d.quantity);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const count = weekdays.length;
  const range = row.quantity < low
    ? '내일은 가장 적게 팔린 날보다 ' + qty(low - row.quantity) + ' 덜 팔릴 것으로 예상해요.'
    : row.quantity > high
      ? '내일은 가장 많이 팔린 날보다 ' + qty(row.quantity - high) + ' 더 팔릴 것으로 예상해요.'
      : '지난 ' + count + '번의 ' + weekday + ' 판매 범위 안에 있어요.';

  if (row.method === 'weekday_mean') {
    const lower = values.filter(n => n < row.average).length;
    const higher = values.filter(n => n > row.average).length;
    const majority = Math.max(lower, higher);
    const times = majority === count ? count + '번 모두' : count + '번 중 ' + majority + '번은';
    const frequency = majority > count / 2
      ? times + ' 평소보다 ' + (higher > lower ? '많이' : '적게') + ' 팔렸어요. '
      : '';
    const estimate = mean === row.quantity
      ? '이 평균을 그대로 내일 예상 수량으로 잡았어요.'
      : '평균을 반올림해 내일은 ' + qty(row.quantity) + '로 예상해요.';
    explanations.push([weekday + ' 판매량', frequency + '총 ' + qty(values.reduce((a,b) => a+b,0))
      + '가 팔려 하루 평균은 ' + qty(mean) + '예요. ' + estimate]);
    return {mean, range: null, explanations};
  }

  const current = average(recent.slice(-7));
  const prior = average(recent.slice(-14, -7));
  const gap = Number((current - prior).toFixed(1));
  const trend = Math.abs(gap) < 0.5 ? '거의 같아요.' :
    '하루 평균 ' + qty(Math.abs(gap)) + (gap > 0 ? ' 더 팔렸어요.' : ' 덜 팔렸어요.');
  explanations.push(['최근 판매 흐름', '오늘까지 7일 동안 하루 평균 ' + qty(current.toFixed(1))
    + '가 팔렸어요. 그전 7일(' + qty(prior.toFixed(1)) + ')과 비교하면 ' + trend]);
  const delta = before_weather - all_days_estimate;
  const comparison = Math.abs(delta) < 0.5 ? '평균과 비슷한 ' :
    '평균보다 ' + qty(Math.abs(delta).toFixed(1)) + (delta > 0 ? ' 많은 ' : ' 적은 ');
  explanations.push([weekday + ' 예상', '같은 판매 기록으로 월요일부터 일요일까지 각각 예측하면 하루 평균 '
    + qty(all_days_estimate) + '예요. ' + weekday + '은 ' + comparison + qty(before_weather) + '예요.']);
  if (row.weather_applied && sky) {
    const change = weather_change === 0 ? '날씨를 반영해도 예상 수량은 같아요.'
      : '날씨를 반영하면 ' + qty(before_weather) + '에서 ' + qty(Math.abs(weather_change))
        + (weather_change > 0 ? ' 늘어 ' : ' 줄어 ') + qty(row.quantity) + '가 돼요.';
    explanations.push(['내일 날씨', sky + '. ' + change]);
  }
  return {mean, range, explanations};
}
