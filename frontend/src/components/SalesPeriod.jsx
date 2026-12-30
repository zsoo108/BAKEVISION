import React, {useId, useState} from 'react';
import {recentSalesPeriod, salesPeriodError, seoulToday} from '../services/analyticsView';
import './SalesPeriod.css';

export function useSalesPeriod(initialDays = 7) {
  const [preset, setPreset] = useState(initialDays);
  const [custom, setCustom] = useState({start: '', end: ''});
  const [badInput, setBadInput] = useState({});
  const today = seoulToday();
  const period = preset ? recentSalesPeriod(today, preset) : custom;
  const error = preset ? '' : salesPeriodError(period, badInput.start || badInput.end);

  function selectPreset(days) {
    if (days === 0 && preset !== 0) {
      setCustom(period);
      setBadInput({});
    }
    setPreset(days);
  }

  function updateDate(field, input) {
    const {value, validity} = input;
    const invalid = validity.badInput;
    setCustom(previous => ({...previous, [field]: value}));
    setBadInput(previous => ({...previous, [field]: invalid}));
  }

  return {preset, period, error, today, selectPreset, updateDate};
}

const periodOptions = [[1, '오늘'], [7, '최근 7일'], [30, '최근 30일'], [0, '직접 선택']];
const dateLabel = date => date.replaceAll('-', '.');

export default function SalesPeriod({preset, selectPreset, period, updateDate, error, label}) {
  const errorId = useId();
  return <section className="card sales-period" aria-label={label}>
    <div className="sales-period-top">
      <div className="sales-period-options" role="group" aria-label="기간 빠른 선택">
        {periodOptions.map(([days, label]) =>
          <button key={days} type="button" className={preset === days ? undefined : 'secondary'}
            aria-pressed={preset === days} onClick={() => selectPreset(days)}>{label}</button>)}
      </div>
      <p className="sales-period-range muted" aria-live="polite">
        <span>조회 기간</span>
        {error ? <span>기간 입력 확인</span> : <strong>
          <time dateTime={period.start}>{dateLabel(period.start)}</time> ~ <time dateTime={period.end}>{dateLabel(period.end)}</time>
        </strong>}
      </p>
    </div>
    {preset === 0 && <div className="sales-period-fields">
      {[['start', '시작일'], ['end', '종료일']].map(([field, label]) =>
        <label key={field}>{label}
          <input type="date" value={period[field]} required
            aria-invalid={Boolean(error)} aria-describedby={error ? errorId : undefined}
            onInput={event => updateDate(field, event.currentTarget)}/>
        </label>)}
    </div>}
    {error && <p className="sales-period-error" id={errorId} role="alert">{error}</p>}
  </section>;
}
