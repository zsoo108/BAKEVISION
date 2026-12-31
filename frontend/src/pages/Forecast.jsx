import React, {useEffect, useState} from 'react';
import {api, money} from '../services/api';
import {tomorrowKst} from '../services/forecastView';
import {precipitationSchedule, weatherDisplay} from '../services/weatherDisplay';
import {locateForecast} from '../services/forecastLocation';
import {ProductImage} from '../components/ProductPicker';
import HourlySales from '../components/HourlySales';
import ForecastEvidence from '../components/ForecastEvidence';
import './Forecast.css';

const calendar = new Intl.DateTimeFormat('ko-KR', {
  timeZone: 'Asia/Seoul', month: 'long', day: 'numeric', weekday: 'long',
});
const number = new Intl.NumberFormat('ko-KR');
const change = new Intl.NumberFormat('ko-KR', {signDisplay: 'exceptZero', maximumFractionDigits: 1});

export default function Forecast() {
  const [region, setRegion] = useState(null);
  const [target, setTarget] = useState(tomorrowKst);
  const [revision, setRevision] = useState(0);
  const [response, setResponse] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    const cancel = locateForecast(navigator.geolocation,
      () => api('/forecast/regions', {signal: controller.signal}), setRegion);
    return () => { cancel(); controller.abort(); };
  }, [target, revision]);
  useEffect(() => {
    const update = () => setTarget(tomorrowKst());
    const timer = setInterval(update, 15000);
    document.addEventListener('visibilitychange', update);
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', update); };
  }, []);
  useEffect(() => {
    if (region === null) return;
    const controller = new AbortController();
    const query = region ? '?region=' + encodeURIComponent(region) : '';
    api('/forecast/tomorrow' + query, {signal: controller.signal, cache: 'no-store'})
      .then(data => {
        if ((data.region_code ?? '') !== region || data.target_date !== target || !data.products?.length) throw new Error('예측 데이터를 확인할 수 없습니다.');
        if (!controller.signal.aborted) setResponse({target, revision, region, data});
      })
      .catch(error => { if (!controller.signal.aborted) setResponse({target, revision, region, error: error.message}); });
    return () => controller.abort();
  }, [target, revision, region]);

  const current = response?.target === target && response.revision === revision && response.region === region ? response : null;
  return <div className="forecast-page">
    <div className="page-title"><h1>내일 판매 예측</h1>
      <button type="button" className="secondary" disabled={!current}
        onClick={() => {setRegion(null); setRevision(value => value + 1);}}>새로고침</button>
    </div>
    {!current ? <p role="status">판매 기록과 내일 예보를 확인하고 있어요.</p>
      : current.error ? <p className="error" role="alert">{current.error}</p>
      : <Results {...current.data}/>}
  </div>;
}

const weatherNotice = {
  weather_key_missing: '기상청 인증키를 등록하면 내일 날씨도 반영해요.',
  weather_auth_failed: '기상청 인증키와 활용 승인을 확인해 주세요.',
  weather_location_missing: '위치를 허용하고 새로고침하면 가까운 지역의 예보를 확인할 수 있어요.',
  weather_location_invalid: '매장 위치를 확인할 수 없어요.',
  weather_rate_limited: '기상청 예보 조회 한도에 도달했어요.',
};

function Results({target_date, weather, products, hourly, region_code, weather_issue, forecast_region}) {
  const [selected, setSelected] = useState(null);
  const display = weatherDisplay(weather);
  const schedule = precipitationSchedule(weather);
  const rows = [...products].sort((a,b) => b.quantity - a.quantity || a.product_id - b.product_id);
  const sum = key => rows.reduce((value, row) => value + row[key], 0);
  return <div className="forecast-layout">
    <div className="forecast-left">
      <section className="card forecast-summary">
        <div className="forecast-date">
          <h2>예상 판매량</h2>
          <time dateTime={target_date}>{calendar.format(new Date(target_date + 'T00:00:00+09:00'))}</time>
        </div>
        <div className="forecast-total"><strong>{number.format(sum('quantity'))}</strong>개</div>
        <div className="forecast-revenue"><span>예상 매출</span><strong>{money(sum('revenue'))}</strong></div>
        {display ? <div className="forecast-weather">
          <div className="forecast-sky">
            <span aria-hidden="true">{display.emoji}</span>
            <strong>{weather.region}</strong>
            <span className="muted">{region_code ? '인근' : '기본'}</span>
          </div>
          <div className="forecast-temperatures">
            <span>최저 <strong>{number.format(weather.temperature_min_c)}°C</strong></span>
            <span>최고 <strong>{number.format(weather.temperature_max_c)}°C</strong></span>
          </div>
          <div className="forecast-weather-line">{display.label} · 최대 강수확률 {weather.precipitation_probability_max}%</div>
          {schedule.length > 0 && <ol className="forecast-precip" aria-label="시간별 비와 눈 예보">
            {schedule.map(([time, event]) => <li key={time}><b>{time}</b> {event}</li>)}
          </ol>}
        </div> : <div className="forecast-weather">
          <div className="forecast-sky">
            {forecast_region && <strong>{forecast_region} 인근</strong>}
            <span className="muted">날씨 미반영</span>
          </div>
          <div className="forecast-weather-line">{weatherNotice[weather_issue] || '기상청 예보를 불러오지 못했어요. 잠시 후 새로고침해 주세요.'}</div>
        </div>}
      </section>
      <HourlySales hourly={hourly} targetDate={target_date}/>
    </div>
    <section className="card forecast-products">
      <div className="forecast-list-title">
        <h2 id="forecast-list-title">품목별 예상 판매량</h2>
        <span>{rows.length}개 품목</span>
      </div>
      <table className="forecast-table" aria-labelledby="forecast-list-title">
        <colgroup><col/><col/><col/><col/><col/></colgroup>
        <thead><tr><th scope="col">품목</th><th scope="col"><span className="forecast-long-label">최근 30일 </span>일평균</th>
          <th scope="col">내일 예상</th><th scope="col"><span className="forecast-long-label">평균 대비 </span>증감</th>
          <th scope="col"><span className="forecast-long-label">예측 </span>근거</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.product_id} onClick={() => setSelected(row)}>
          <th scope="row"><span className="forecast-item">
            <ProductImage product={row} className="forecast-photo"/>{row.name}
          </span></th>
          <td className="forecast-mean">{number.format(row.average)}개</td>
          <td className="forecast-estimate">{number.format(row.quantity)}개</td>
          <td><span className="forecast-delta" data-sign={Math.sign(row.difference)}>
            {change.format(row.difference)}개</span></td>
          <td><button className="forecast-why" type="button" aria-haspopup="dialog"
            aria-label={row.name + ' 예측 근거 보기'} onClick={event => {
              event.stopPropagation();
              setSelected(row);
            }}><span>보기</span><svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M6 3.5 10.5 8 6 12.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" fill="none"/>
            </svg></button></td>
        </tr>)}</tbody>
      </table>
    </section>
    {selected && <ForecastEvidence row={selected} target={target_date} weather={weather} onClose={() => setSelected(null)}/>}
  </div>;
}
