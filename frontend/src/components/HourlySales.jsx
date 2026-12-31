import React from 'react';
import './HourlySales.css';

const count = new Intl.NumberFormat('ko-KR');
const dayName = new Intl.DateTimeFormat('ko-KR', {weekday:'long', timeZone:'Asia/Seoul'});

export default function HourlySales({hourly = [], targetDate}) {
  const peak = Math.max(0, ...hourly.map(row => row.quantity));
  const columns = hourly.length <= 12 ? hourly.length : Math.ceil(hourly.length / 2);
  const weekday = targetDate && dayName.format(new Date(targetDate + 'T00:00:00+09:00'));
  const title = targetDate ? '시간대별 예상 판매량' : '시간대별 판매량';
  return <section className="card hourly-sales">
    <div className="card-head">
      <h2>{title}</h2>
      <span>단위 · 개</span>
    </div>
    {!hourly.length ? <p className="hourly-empty" role="status">같은 요일의 판매 기록이 부족해요.</p> : <>
      {weekday && <p className="hourly-basis">최근 4주 {weekday}의 시간대별 판매 비중 기준</p>}
      <ul className="hourly-bars" style={{'--hours':columns}} aria-label={title}>
        {hourly.map(({hour, quantity}) => {
          const isPeak = peak > 0 && quantity === peak;
          return <li key={hour} className={isPeak ? 'peak' : ''}
            aria-label={hour + '시 ' + count.format(quantity) + '개' + (isPeak ? ', 최다 판매' : '')}>
            <span className="hourly-time">{String(hour).padStart(2,'0')}<span>시</span></span>
            <div className="hourly-column">
              <div style={{height:(peak ? quantity/peak*100 : 0)+'%'}}>
                <strong>{count.format(quantity)}</strong>
              </div>
            </div>
          </li>;
        })}
      </ul>
    </>}
  </section>;
}
