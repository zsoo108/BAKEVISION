import {api, money} from '../services/api';
import {seoulToday} from '../services/analyticsView';
import React, {useEffect, useState} from 'react';
import WeatherSalesForecast from './WeatherSalesForecast';
import './Forecast.css';

export default function Forecast() {
  const [showWeather, setShowWeather] = useState(false);
  return <div className="forecast-page">
    <div className="page-title"><h1>내일 판매 예측</h1></div>
    <MonthForecast/>
    <details onToggle={event => setShowWeather(event.currentTarget.open)} className="card">
      <summary>날씨에 따른 예상 판매량 비교</summary>
      {showWeather && <WeatherSalesForecast/>}
    </details>
  </div>;
}

function MonthForecast() {
  const [today, setToday] = useState(seoulToday);
  const [result, setResult] = useState(null);
  useEffect(() => {
    const timer = setInterval(() => setToday(seoulToday()), 15000);
    const controller = new AbortController();
    api('/forecast/month', {signal: controller.signal})
      .then(data => { if (!controller.signal.aborted) setResult(data); })
      .catch(error => { if (!controller.signal.aborted) setResult({error: error.message}); });
    return () => { clearInterval(timer); controller.abort(); };
  }, [today]);
  if (result?.error) return <p role="alert" className="error">{result.error}</p>;
  if (!result) return <p role="status">판매 기록을 불러오는 중…</p>;
  const {coverage} = result;
  const rows = [...result.products].sort((a,b) => b.quantity - a.quantity || a.product_id - b.product_id);
  const total = key => rows.reduce((sum, row) => sum + row[key], 0);
  return <>
    <section className="card forecast-summary">
      <h2>{result.target_date} 예상 판매량</h2>
      <div className="forecast-total"><strong>{total('quantity')}</strong>개</div>
      <p>예상 매출 <strong>{money(total('revenue'))}</strong></p>
      <p className="muted">{coverage.first_date} ~ {coverage.last_date} 판매 기록 기준</p>
    </section>
    <section className="card forecast-products">
      <h2>품목별 예상 판매량</h2>
      <table className="forecast-table">
        <thead><tr><th scope="col">품목</th><th scope="col">30일 누적</th><th scope="col">내일 예상</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.product_id}>
          <th scope="row">{row.name}</th>
          <td>{row.total.toLocaleString('ko-KR')}개</td>
          <td className="forecast-weather-value">{row.quantity}개</td>
        </tr>)}</tbody>
      </table>
    </section>
  </>;
}
