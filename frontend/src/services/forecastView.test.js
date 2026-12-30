import assert from 'node:assert/strict';
import test from 'node:test';
import {salesDates, salesPoints, summarizeSalesForecast, tomorrowKst, weeklyBarColors} from './forecastView.js';
import {weatherDisplay} from './weatherDisplay.js';

test('weather display uses hourly WMO codes for rain timing and duration', () => {
  const weather = {weather_code: 63, condition: '비', precipitation_probability_max: 100};
  const hours = (start, end, code = 51) => Array.from({length: 24}, (_, hour) => hour >= start && hour <= end ? code : 0);
  assert.deepEqual(weatherDisplay({...weather, hourly_weather_codes: hours(14, 17)}),
    {emoji: '🌦️', label: '오후 한때 비', hours: '14~17시'});
  assert.deepEqual(weatherDisplay({...weather, hourly_weather_codes: hours(0, 17)}),
    {emoji: '🌧️', label: '종일 비'});
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(0, 16)}).label, '한때 비');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(6, 9, 80)}).label, '오전 한때 비');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(18, 20)}).label, '저녁 한때 비');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(8, 8, 97)}).emoji, '⛈️');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(8, 8, 71)}).emoji, '🌨️');
  const interrupted = Array.from({length: 24}, (_, hour) => hour === 10 ? 0 : 51);
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: interrupted}).label, '간헐적 비');
});

test('weather display does not invent hours or use a rain probability as evidence', () => {
  const rain = {weather_code: 80, condition: '소나기', precipitation_probability_max: 100};
  for (const hourly_weather_codes of [undefined, [63], Array(24).fill(null), Array(24).fill(0)]) {
    assert.deepEqual(weatherDisplay({...rain, hourly_weather_codes}), {emoji: '🌧️', label: '비 예보'});
  }
  assert.equal(weatherDisplay(null), null);
  assert.equal(weatherDisplay({weather_code: 999, condition: '알 수 없음'}), null);
  for (const [weather_code, condition, emoji] of [[0, '맑음', '☀️'], [1, '대체로 맑음', '🌤️'], [2, '구름 조금', '🌤️'], [3, '흐림', '☁️'], [45, '안개', '🌫️']]) {
    assert.deepEqual(weatherDisplay({weather_code, condition}), {emoji, label: condition});
  }
});

test('seven-day sales crosses the month boundary and preserves zero versus missing', () => {
  const dates = salesDates('2026-12-02');
  assert.deepEqual(dates, ['2026-11-26','2026-11-27','2026-11-28','2026-11-29','2026-11-30','2026-12-01','2026-12-02']);
  const history = {
    coverage: {first_date:'2026-11-27', last_date:'2026-12-01'},
    days: [
      {date:'2026-11-27', order_count:2, quantity_sold:4, products:[{product_id:1,quantity_sold:4}]},
      {date:'2026-12-01', order_count:1, quantity_sold:2, products:[{product_id:2,quantity_sold:2}]},
    ],
  };
  assert.deepEqual(salesPoints(dates, history, '').map(point=>point.value), [null,4,0,0,0,2,null]);
  const selected = salesPoints(dates, history, '1');
  assert.deepEqual(selected.map(point=>point.value), [null,4,0,0,0,0,null]);
  assert.deepEqual(selected.map(point=>point.orderCount), [null,2,0,0,0,1,null]);
  const empty = {coverage:{first_date:null,last_date:null},days:[]};
  assert.ok(salesPoints(dates, empty, '').every(point=>point.value===null));
});

test('weekly colors follow descending values and use the earlier date on ties', () => {
  const points = [
    {date: '2026-11-17', value: 8},
    {date: '2026-11-18', value: 12},
    {date: '2026-11-19', value: 12},
    {date: '2026-11-20', value: 12},
  ];
  assert.deepEqual(weeklyBarColors(points), ['#9EAFBF', '#E66B65', '#F2A65A', '#9EAFBF']);
  assert.deepEqual(weeklyBarColors(points.map((point, i) => ({...point, value: i}))),
    ['#9EAFBF', '#9EAFBF', '#F2A65A', '#E66B65']);
  assert.deepEqual(points.map(point => point.value), [8, 12, 12, 12]);
  assert.deepEqual(weeklyBarColors([{date:'2026-11-17',value:null},{date:'2026-11-18',value:0},{date:'2026-11-19',value:5}]),
    ['#9EAFBF','#F2A65A','#E66B65']);
});

const products = Array.from({length: 8}, (_, class_id) => ({
  class_id, product_name: '빵 ' + class_id, base: class_id * 5, adjusted: class_id * 4 + 1,
}));

test('sales forecast totals sum displayed model quantities and compare them with the baseline', () => {
  const result = summarizeSalesForecast(products);
  assert.equal(result.rows.length, 8);
  assert.deepEqual([result.baseline, result.weather, result.difference, result.changeRate], [140, 120, -20, -20 / 140]);
  assert.deepEqual(result.rows[0], {classId: 0, name: '빵 0', baseline: 0, weather: 1, difference: 1, changeRate: null});
  assert.equal(result.rows[7].changeRate, -6 / 35);
  assert.equal(summarizeSalesForecast(products.map(product => ({...product, base: 0}))).changeRate, null);
});

test('sales forecast accepts variable catalog sizes and refuses empty, duplicate, or invalid results', () => {
  const small = summarizeSalesForecast(products.slice(0, 3));
  assert.equal(small.rows.length, 3);
  assert.equal(small.weather, 15);
  assert.equal(summarizeSalesForecast([]), null);
  assert.equal(summarizeSalesForecast([...products.slice(1), products[1]]), null);
  assert.equal(summarizeSalesForecast([...products.slice(1), {...products[0], adjusted: -1}]), null);
  assert.equal(summarizeSalesForecast([...products.slice(1), {...products[0], adjusted: 2.5}]), null);
});

test('tomorrow changes at the Korean midnight boundary', () => {
  assert.equal(tomorrowKst(Date.parse('2026-12-30T14:59:59Z')), '2026-12-31');
  assert.equal(tomorrowKst(Date.parse('2026-12-30T15:00:00Z')), '2027-01-01');
});
