import React, {useEffect, useRef} from 'react';
import {ProductImage} from './ProductPicker';
import {explainForecast} from '../services/forecastReasons';
import {weatherDisplay} from '../services/weatherDisplay';

const value = new Intl.NumberFormat('ko-KR', {maximumFractionDigits: 2});
const signed = new Intl.NumberFormat('ko-KR', {maximumFractionDigits: 1, signDisplay: 'exceptZero'});
const weekday = new Intl.DateTimeFormat('ko-KR', {weekday:'long', timeZone:'Asia/Seoul'});
const short = date => date.slice(5).replace('-', '/');

function SalesBars({days}) {
  const peak = Math.max(1, ...days.map(d => d.quantity));
  return <ol className="evidence-bars">
    {days.map(d => <li key={d.date}>
      <div><span style={{height: (d.quantity / peak * 100) + '%'}}><b>{d.quantity}개</b></span></div>
      <time dateTime={d.date}>{d.predicted ? '내일 예상' : short(d.date)}</time>
    </li>)}
  </ol>;
}

export default function ForecastEvidence({row, target, weather, onClose}) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    el.showModal();
    return () => el.close();
  }, []);
  const {weekdays} = row.evidence;
  const dayName = weekday.format(new Date(target + 'T00:00:00+09:00'));
  const days = [...weekdays, {date:target, quantity:row.quantity, predicted:true}];
  const display = weatherDisplay(weather);
  const sky = display && display.label +
    ' · 최저 ' + weather.temperature_min_c + '°C, 최고 ' + weather.temperature_max_c + '°C';
  const {mean, range, explanations} = explainForecast(row, dayName, sky);
  const diff = row.difference;
  return <dialog ref={ref} className="forecast-evidence" aria-labelledby="evidence-title"
    onCancel={onClose} onClick={event => { if (event.target === ref.current) onClose(); }}>
    <div className="evidence-body">
      <header>
        <ProductImage product={row} className="forecast-photo"/>
        <h2 id="evidence-title">{row.name} 예측 근거</h2>
        <button className="secondary" type="button" onClick={onClose} aria-label="닫기">×</button>
      </header>
      <div className="evidence-summary">
        <span>내일 예상 <strong>{row.quantity}개</strong></span>
        <span>30일 일평균 {value.format(row.average)}개</span>
        <b className="forecast-delta" data-sign={Math.sign(diff)}>{signed.format(diff)}개</b>
      </div>
      <section className="evidence-reasons" aria-label="예상 수량을 정한 이유">
        {explanations.map(([title, text]) => <div className="evidence-reason" key={title}>
          <h3>{title}</h3><p>{text}</p>
        </div>)}
      </section>
      <section className="evidence-history">
        <h3>지난 {weekdays.length}번의 {dayName}과 내일 <span>{dayName} 평균 {value.format(mean)}개</span></h3>
        <SalesBars days={days}/>
        {range && <p>{range}</p>}
      </section>
    </div>
  </dialog>;
}
