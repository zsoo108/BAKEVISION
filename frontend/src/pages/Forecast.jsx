import {api, money} from '../services/api';
import {seoulToday} from '../services/analyticsView';
import React, {useEffect, useState} from 'react';
import WeatherSalesForecast from './WeatherSalesForecast';
import './Forecast.css';

export default function Forecast() {
  const [demoMode, setDemoMode] = useState(true);

  return <div className="forecast-page">
    <div className="page-title"><div><h1>내일 판매 예측</h1></div></div>
    <div className="forecast-modes card" role="group" aria-label="수요예측 모드">
      <button type="button" className={demoMode ? 'secondary' : undefined}
        aria-pressed={!demoMode} onClick={() => setDemoMode(false)}>날씨 AI 예측</button>
      <button type="button" className={demoMode ? undefined : 'secondary'}
        aria-pressed={demoMode} onClick={() => setDemoMode(true)}>가상 판매 30일</button>
    </div>
    <p className="forecast-notice">
      <strong>가상 판매 데이터 기반 예측</strong>
      {' · '}
      {demoMode ? '최근 30일 중 내일과 같은 요일의 품목별 평균 판매량을 반올림했습니다.'
        : '별도 가상 이력으로 학습한 LightGBM 모델에 내일 예보를 반영합니다.'}
    </p>
    {demoMode ? <MonthForecast/> : <WeatherSalesForecast/>}
  </div>;
}

function MonthForecast() {
  const [today, setToday] = useState(seoulToday);
  const [result, setResult] = useState(null);
  useEffect(() => {
    const timer = setInterval(() => setToday(seoulToday()), 15000);
    const controller = new AbortController();
    api('/analytics/demo-month', {signal: controller.signal})
      .then(data => { if (!controller.signal.aborted) setResult(data); })
      .catch(error => { if (!controller.signal.aborted) setResult({error: error.message}); });
    return () => { clearInterval(timer); controller.abort(); };
  }, [today]);
  if (result?.error) return <p role="alert" className="error">{result.error}</p>;
  if (!result) return <p role="status">가상 판매 기록을 불러오는 중…</p>;
  const {coverage, forecast, summary} = result;
  const rows = [...forecast.products].sort((a,b) => b.quantity - a.quantity || a.product_id - b.product_id);
  const total = key => rows.reduce((sum, row) => sum + row[key], 0);
  return <>
    <section className="card forecast-summary">
      <h2>{forecast.target_date} 예상 판매량</h2>
      <div className="forecast-total"><strong>{total('quantity')}</strong>개</div>
      <p>예상 매출 <strong>{money(total('revenue'))}</strong></p>
      <p className="muted">{coverage.first_date} ~ {coverage.last_date} · 같은 요일 {forecast.sample_days}일 기준</p>
    </section>
    <section className="card forecast-products">
      <h2>품목별 예상 판매량</h2>
      <table className="forecast-table">
        <thead><tr><th scope="col">품목</th><th scope="col">30일 누적</th><th scope="col">내일 예상</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.product_id}>
          <th scope="row">{row.name}</th>
          <td>{summary.daily.reduce((sum, day) => sum + (day.quantities[row.product_id] ?? 0), 0).toLocaleString('ko-KR')}개</td>
          <td className="forecast-weather-value">{row.quantity}개</td>
        </tr>)}</tbody>
      </table>
    </section>
  </>;
}
