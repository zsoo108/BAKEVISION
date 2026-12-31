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
const dateLabel = date => date.slice(2).replaceAll('-', '.');

export default function SalesPeriod({title, preset, selectPreset, period, updateDate, error, label}) {
  const errorId = useId();
  return <header className="report-heading">
    <h1>{title}</h1>
    <section className="sales-period" aria-label={label}>
      {preset === 0 ? <div className="sales-period-fields">
        {[['start', '시작일'], ['end', '종료일']].map(([field, label]) =>
          <React.Fragment key={field}>
            {field === 'end' && <span aria-hidden="true">~</span>}
            <input type="date" aria-label={label} value={period[field]} required
              aria-invalid={Boolean(error)} aria-describedby={error ? errorId : undefined}
              onInput={event => updateDate(field, event.currentTarget)}/>
          </React.Fragment>)}
      </div> : <p className="sales-period-range" aria-live="polite">
        <time dateTime={period.start}>{dateLabel(period.start)}</time>
        {period.start !== period.end && <> ~ <time dateTime={period.end}>{dateLabel(period.end)}</time></>}
      </p>}
      <div className="sales-period-options" role="group" aria-label="기간 빠른 선택">
        {periodOptions.map(([days, label]) =>
          <button key={days} type="button" aria-pressed={preset === days}
            onClick={() => selectPreset(days)}>{label}</button>)}
      </div>
    </section>
    {error && <p className="error sales-period-error" id={errorId} role="alert">{error}</p>}
  </header>;
}
