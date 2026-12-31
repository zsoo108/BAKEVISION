import assert from 'node:assert/strict';
import test from 'node:test';
import {salesDates, salesPoints, summarizeSalesForecast, tomorrowKst, weeklyBarColors} from './forecastView.js';
import {locateForecast, nearestRegion} from './forecastLocation.js';
import {explainForecast} from './forecastReasons.js';
import {precipitationSchedule, weatherDisplay} from './weatherDisplay.js';

test('weather display uses hourly WMO codes for rain timing and duration', () => {
  const weather = {weather_code: 63, condition: '비', precipitation_probability_max: 100};
  const hours = (start, end, code = 61) => Array.from({length: 24}, (_, hour) => hour >= start && hour <= end ? code : 0);
  assert.deepEqual(weatherDisplay({...weather, hourly_weather_codes: hours(14, 17)}),
    {emoji: '🌦️', label: '오후 한때 비', hours: '14~17시'});
  assert.deepEqual(weatherDisplay({...weather, hourly_weather_codes: hours(0, 17)}),
    {emoji: '🌧️', label: '종일 비'});
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(0, 16)}).label, '한때 비');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(6, 9, 80)}).label, '오전 한때 비');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(18, 20)}).label, '저녁 한때 비');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(8, 8, 97)}).emoji, '⛈️');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(8, 8, 71)}).emoji, '🌨️');
  assert.equal(weatherDisplay({...weather, hourly_weather_codes: hours(14, 19, 53)}).label, '이슬비');
  assert.equal(weatherDisplay({...weather, weather_code:68, hourly_weather_codes: hours(14, 19, 68)}).label, '비 또는 눈');
  assert.equal(weatherDisplay({...weather, weather_code:80, hourly_weather_codes: hours(14, 19, 80)}).label, '소나기');
  const mixed = [...Array(14).fill(3), 61, 68, 68, 71, 71, 71, 71, 3, 2, 0];
  assert.deepEqual(weatherDisplay({...weather, weather_code:68, hourly_weather_codes: mixed}),
    {emoji:'🌨️', label:'비 또는 눈', hours:'14~20시'});
  assert.deepEqual(precipitationSchedule({hourly_weather_codes:mixed}),
    [['14시','비 시작'],['15시','비·눈'],['17시','눈'],['21시쯤','그침']]);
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

test('PC location maps to nearest Korean station locally or falls back', () => {
  const stations = [{code:'seoul', latitude:37.564, longitude:126.98},
    {code:'busan', latitude:35.16, longitude:129.16}];
  assert.equal(nearestRegion({latitude:35.165, longitude:129.155},stations),'busan');
  assert.equal(nearestRegion({latitude:37.57, longitude:126.99},stations),'seoul');
  assert.equal(nearestRegion({latitude:0, longitude:0},stations),'');
  assert.equal(nearestRegion({latitude:NaN, longitude:127},stations),'');
});

test('denied permission uses default without requesting station list', () => {
  const geo = {getCurrentPosition: (_, reject) => reject()};
  const results = [];
  const stop = locateForecast(geo, () => assert.fail(), code => results.push(code));
  assert.deepEqual(results, ['']);
  stop();
});

test('lookup returns a code only and ignores responses after cleanup', async () => {
  const geo = {getCurrentPosition: success => success({coords:{latitude:35.165,longitude:129.155}})};
  const list = () => Promise.resolve({regions:[{code:'busan',latitude:35.16,longitude:129.16}]});
  const results = [];
  const stop = locateForecast(geo, list, code => results.push(code));
  locateForecast(geo, list, code => results.push(code))();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(results, ['busan']);
  stop();
});

const daysOf = quantities => quantities.map(quantity => ({quantity}));
const evidence = {
  recent: daysOf([...Array(7).fill(45), ...Array(7).fill(51)]),
  weekdays: daysOf([55,54,51,59]), before_weather:48, all_days_estimate:50.9, weather_change:-6,
};

test('sales reasons separate actual Thursday sales, weekday comparisons and weather', () => {
  const row = {quantity:42, average:51.7, weather_applied:true, evidence};
  const result = explainForecast(row, '목요일', '비 또는 눈');
  assert.equal(result.mean, 54.75);
  assert.match(result.range, /9개 덜/);
  assert.match(result.explanations[0][1], /6개 더/);
  assert.match(result.explanations[1][1], /50.9개.*2.9개 적은 48개/);
  assert.match(result.explanations[2][1], /비 또는 눈.*48개에서 6개 줄어 42개/);
  assert.doesNotMatch(JSON.stringify(result), /LightGBM|모델|기준값/);
});

test('sales reasons avoid weather when unavailable and flag unusually high estimates', () => {
  const row = {quantity:62, evidence:{...evidence, before_weather:62, weather_change:0}};
  const result = explainForecast(row, '토요일', null);
  assert.match(result.range, /3개 더/);
  assert.equal(result.explanations.length, 2);
  assert.doesNotMatch(JSON.stringify(result), /날씨|기온/);
});

test('weekday mean reasons use the exact four days and only explain rounding if needed', () => {
  const row = {method:'weekday_mean', quantity:8, average:13,
    evidence:{weekdays:daysOf([6,10,11,4])}};
  const result = explainForecast(row, '목요일', '소나기');
  assert.equal(result.explanations.length, 1);
  assert.match(result.explanations[0][1], /총 31개.*7.75개.*반올림.*8개/);
  assert.doesNotMatch(JSON.stringify(result), /소나기/);
  row.evidence.weekdays = daysOf([8,8,8,8]);
  assert.doesNotMatch(explainForecast(row,'목요일',null).explanations[0][1], /반올림/);
});

test('precipitation timing keeps interruptions and does not guess beyond midnight', () => {
  const codes = Array(24).fill(0);
  assert.deepEqual(precipitationSchedule(null), []);
  assert.deepEqual(precipitationSchedule({hourly_weather_codes:[61,0]}), []);
  assert.deepEqual(precipitationSchedule({hourly_weather_codes:codes}), []);
  codes[0] = 71;
  codes[14] = codes[15] = 80;
  codes[22] = codes[23] = 61;
  assert.deepEqual(precipitationSchedule({hourly_weather_codes:codes}), [
    ['0시부터','눈'],['1시쯤','그침'],['14시','소나기 시작'],['16시쯤','그침'],
    ['22시','비 시작'],['밤까지','이어짐'],
  ]);
});
