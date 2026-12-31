import React, {useEffect, useState} from 'react';
import {api} from '../services/api';
import {summarizeSalesForecast, tomorrowKst} from '../services/forecastView';
import {weatherDisplay} from '../services/weatherDisplay';

const number = new Intl.NumberFormat('ko-KR');
const shortDate = new Intl.DateTimeFormat('ko-KR', {timeZone: 'Asia/Seoul', month: 'long', day: 'numeric'});
const signedNumber = new Intl.NumberFormat('ko-KR', {signDisplay: 'exceptZero'});
const signedPercent = new Intl.NumberFormat('ko-KR', {
  style: 'percent', maximumFractionDigits: 1, signDisplay: 'exceptZero',
});

function ForecastDifference({difference, changeRate}) {
  const direction = difference > 0 ? 'increase' : difference < 0 ? 'decrease' : 'unchanged';
  return <span className={`forecast-change ${direction}`}>
    {signedNumber.format(difference)}개
    {changeRate !== null && <small>{signedPercent.format(changeRate)}</small>}
  </span>;
}

const topCount = 5;
const quantityLabel = value => `${number.format(value)}개`;

function ForecastRanking({rows}) {
  const [expanded, setExpanded] = useState(false);
  const ranked = [...rows].sort((left, right) => right.weather - left.weather || left.classId - right.classId);
  const visible = expanded ? ranked : ranked.slice(0, topCount);
  const peak = Math.max(1, ranked[0].weather);

  return <section className="card forecast-ranking">
    <h2 id="forecast-ranking-title">내일 예상 판매량 순위</h2>
    <div id="forecast-ranking-chart" className="forecast-rank-scroll"
      role="region" aria-labelledby="forecast-ranking-title" tabIndex={expanded ? 0 : undefined}>
      <ol className="forecast-rank-bars" role="list">
        {visible.map(row => <li key={row.classId}>
          <span className="forecast-rank-name">{row.name}</span>
          <span className="forecast-rank-track" aria-hidden="true">
            <span style={{width: `${row.weather / peak * 100}%`}}/>
          </span>
          <strong className="forecast-rank-quantity">{quantityLabel(row.weather)}</strong>
        </li>)}
      </ol>
    </div>
    {rows.length > topCount && <button type="button" className="secondary forecast-rank-toggle"
      aria-controls="forecast-ranking-chart" aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
      {expanded ? '접기' : `전체 ${number.format(rows.length)}개 품목 보기`}
    </button>}
  </section>;
}

function ForecastTable({rows}) {
  return <section className="card forecast-products">
    <h2 id="forecast-products-title">품목별 예상 판매량</h2>
    <table className="forecast-table" aria-labelledby="forecast-products-title">
      <thead><tr>
        <th scope="col">품목</th>
        <th scope="col">기본<span className="forecast-long-label"> 예상</span></th>
        <th scope="col">날씨 반영<span className="forecast-long-label"> 예상</span></th>
        <th scope="col"><span className="forecast-long-label">예측 </span>차이</th>
      </tr></thead>
      <tbody>{rows.map(row => <tr key={row.classId}>
        <th scope="row">{row.name}</th>
        <td>{number.format(row.baseline)}개</td>
        <td className="forecast-weather-value">{number.format(row.weather)}개</td>
        <td><ForecastDifference difference={row.difference} changeRate={null}/></td>
      </tr>)}</tbody>
    </table>
  </section>;
}

export default function WeatherSalesForecast() {
  const [targetDate, setTargetDate] = useState(tomorrowKst);
  const [revision, setRevision] = useState(0);
  const [response, setResponse] = useState(null);

  useEffect(() => {
    const checkDate = () => setTargetDate(tomorrowKst());
    const timer = setInterval(checkDate, 15_000);
    document.addEventListener('visibilitychange', checkDate);
    return () => {
      clearInterval(timer);
      document.removeEventListener('visibilitychange', checkDate);
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api('/forecast/demo/weather', {signal: controller.signal, cache: 'no-store'})
      .then(result => {
        if (controller.signal.aborted) return;
        if (result.weather?.date !== targetDate || targetDate !== tomorrowKst()) {
          throw new Error('예보 날짜를 확인할 수 없습니다. 다시 조회하세요.');
        }
        setResponse({targetDate, revision, result});
      })
      .catch(error => {
        if (!controller.signal.aborted) setResponse({targetDate, revision, error: error.message});
      });
    return () => controller.abort();
  }, [targetDate, revision]);

  const refresh = () => {
    setTargetDate(tomorrowKst());
    setRevision(value => value + 1);
  };
  const current = response?.targetDate === targetDate && response.revision === revision ? response : null;
  const weather = current?.result?.weather;
  const display = weatherDisplay(weather);
  const prediction = current?.result?.recommendation;
  const forecast = prediction?.target_date === targetDate ? summarizeSalesForecast(prediction.products) : null;
  const unavailable = prediction?.unavailable_products ?? [];
  const predictionError = current?.result?.prediction_error?.message
    ?? '예보는 조회됐지만 내일 예상 판매량을 표시할 수 없습니다.';

  return <>
    <div className="forecast-feature-row">
      <section className="card forecast-summary">
        <div className="card-head">
          <h2>내일 예상 판매량</h2>
          {weather && <button type="button" className="text" onClick={refresh}>예보 새로고침</button>}
        </div>
        {current && <p className="forecast-weather-line">{display ? <>
          <span className="forecast-weather-emoji" aria-hidden="true">{display.emoji}</span>
          <span><time dateTime={targetDate}>{shortDate.format(new Date(`${targetDate}T00:00:00+09:00`))}</time>
            {' · '}{display.label}{display.hours && ` · ${display.hours}`}</span>
        </> : '날씨 정보 없음'}</p>}
        {weather &&
          <p className="muted forecast-weather-source">
            {weather.region}{weather.default_location && ' (기본 위치)'} · <a href="https://www.data.go.kr/data/15084084/openapi.do">기상청 단기예보</a>
          </p>
        }
        {!forecast && (current ? <div role="alert" className="error">
          <p>{current.error ? `${current.error} 내일 예상 판매량을 표시할 수 없습니다.` : predictionError}</p>
          <button type="button" className="text" onClick={refresh}>다시 시도</button>
        </div> : <p role="status" className="muted">내일 예보와 판매량 예측을 불러오는 중…</p>)}
        {weather && forecast && <div className="forecast-overview">
          <div className="forecast-primary">
            <div className="forecast-total"><strong>{number.format(forecast.weather)}</strong><span>개</span></div>
            <p className="muted">날씨 반영 AI 예상 판매량</p>
          </div>
          <dl className="forecast-comparison">
            <div><dt>기본 예상 판매량</dt><dd>{number.format(forecast.baseline)}개</dd></div>
            <div><dt>기본 예측 대비</dt><dd><ForecastDifference difference={forecast.difference} changeRate={forecast.changeRate}/></dd></div>
          </dl>
        </div>}
      </section>
      {weather && forecast && <ForecastRanking key={`${targetDate}-${revision}`} rows={forecast.rows}/>}
    </div>
    {weather && forecast && <>
      <ForecastTable rows={forecast.rows}/>
      {unavailable.length > 0 && <p className="muted forecast-notice">
        {forecast.rows.length + unavailable.length}개 운영 품목 중 모델이 학습한 {forecast.rows.length}개 품목의 예측을 표시합니다.
        {' '}예측 미지원 · {unavailable.map(item => item.product_name).join(', ')}
      </p>}
    </>}
  </>;
}
