import React, {useEffect, useState} from 'react';
import {Bar, BarChart, CartesianGrid, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {dailySalesPoints, dailyWindow} from '../services/analyticsView';
import {api, dateQuery, money} from '../services/api';
import SalesPeriod, {useSalesPeriod} from '../components/SalesPeriod';
import './Dashboard.css';

const number = new Intl.NumberFormat('ko-KR');
const quantity = value => `${number.format(value)}개`;
const orders = value => `${number.format(value)}건`;
const axisTick = {fontSize: 11, fill: 'var(--muted)'};
function DailyTooltip({active, payload}) {
  const point = payload?.[0]?.payload;
  if (!active || !point) return null;
  return <div className="analytics-tooltip">
    <strong>{point.date}</strong>
    {point.orders === null ? <p>기록 없음</p> : <>
      <p>매출액 {point.revenue === null ? '기록 없음' : money(point.revenue)}</p>
      <p>판매 수량 {quantity(point.quantity)} · 완료 주문 {orders(point.orders)}</p>
    </>}
  </div>;
}

function DailyTrend({start, end, revenueRows, demoHistory}) {
  const [page, setPage] = useState(0);
  const [result, setResult] = useState(null);
  const window = dailyWindow(start, end, page);
  const query = dateQuery(window.start, window.end);

  useEffect(() => {
    if (demoHistory) return;
    const controller = new AbortController();
    api(`/analytics/sales-history${query}`, {signal: controller.signal})
      .then(history => { if (!controller.signal.aborted) setResult({query, history}); })
      .catch(error => { if (!controller.signal.aborted) setResult({query, error: error.message}); });
    return () => controller.abort();
  }, [query, demoHistory]);

  const current = demoHistory ? {history: demoHistory} : result?.query === query ? result : null;
  const points = current?.history ? dailySalesPoints(window.dates, revenueRows, current.history) : [];
  const hasMissing = points.some(point => point.revenue === null);
  const hasZero = points.some(point => point.orders === 0);
  const hasRevenue = points.some(point => point.revenue > 0);

  return <section className="card analytics-daily">
    <div className="card-head">
      <h2>일별 매출 추이</h2>
      {(window.hasEarlier || page > 0) && <div className="analytics-day-nav">
        <button type="button" className="text" disabled={!window.hasEarlier} onClick={() => setPage(page + 1)}>이전 날짜</button>
        <button type="button" className="text" disabled={page === 0} onClick={() => setPage(page - 1)}>다음 날짜</button>
      </div>}
    </div>
    <p className="muted analytics-window">{window.start} ~ {window.end}</p>
    {current?.error ? <p className="error" role="alert">{current.error}</p>
      : !current ? <p role="status" className="muted">일별 기록을 불러오는 중…</p>
      : <>
        <ResponsiveContainer width="100%" height={hasRevenue ? 185 : 84}>
          <BarChart data={points} margin={{top: 6, right: 9, left: 0, bottom: 3}}>
            <CartesianGrid stroke="var(--border)" vertical={false}/>
            <XAxis dataKey="date" tick={axisTick} minTickGap={10} tickFormatter={date => date.slice(5).replace('-', '/')}/>
            <YAxis width="auto" tick={axisTick} allowDecimals={false} tickFormatter={money}
              domain={hasRevenue ? [0, 'auto'] : [0, 1]} ticks={hasRevenue ? undefined : [0]}/>
            <Tooltip filterNull={false} content={<DailyTooltip/>}/>
            <Bar dataKey="revenue" name="매출액" fill="var(--text)" maxBarSize={36} radius={[4, 4, 0, 0]} isAnimationActive={false}/>
            {points.filter(point => point.revenue === null || point.orders === 0).map(point =>
              <ReferenceDot key={point.date} x={point.date} y={0} r={3} fill="var(--card)" stroke="var(--muted)"
                shape={point.revenue === null ? ({cx, cy}) => <path d={`M ${cx - 4} ${cy} h 8`} stroke="var(--muted)"/> : undefined}/>)}
          </BarChart>
        </ResponsiveContainer>
        {(hasZero || hasMissing) && <p className="muted analytics-note">
          {hasZero && '○ 0건 · 기록 범위 내 완료 주문 없음'}
          {hasZero && hasMissing && '　'}
          {hasMissing && '— 기록 없음'}
        </p>}
      </>}
  </section>;
}

function PopularProducts({products}) {
  const [expanded, setExpanded] = useState(false);
  const ranked = [...products].sort((left, right) => right.quantity - left.quantity || left.product_id - right.product_id);
  const visible = expanded ? ranked : ranked.slice(0, 5);
  const peak = ranked[0].quantity || 1;

  return <section className="card analytics-popular">
    <h2>인기 상품 TOP 5</h2>
    <ol id="analytics-product-ranking" className="analytics-ranks">
      {visible.map(item => <li key={item.product_id}>
        <div className="analytics-rank-entry">
          <span className="analytics-product-name">{item.name}</span>
          <strong className="analytics-amount">{quantity(item.quantity)}</strong>
          <span className="analytics-amount analytics-revenue" tabIndex={0}>
            {money(item.revenue)}
            <span className="analytics-tooltip analytics-product-tooltip" aria-hidden="true">매출액 {money(item.revenue)}</span>
          </span>
        </div>
        <div className="analytics-track" aria-hidden="true"><span style={{width: `${item.quantity / peak * 100}%`}}/></div>
      </li>)}
    </ol>
    {ranked.length > 5 && <button type="button" className="secondary analytics-rank-toggle"
      aria-expanded={expanded} aria-controls="analytics-product-ranking" onClick={() => setExpanded(value => !value)}>
      {expanded ? '접기' : '전체 상품 보기'}
    </button>}
  </section>;
}

function HourlySales({hourly}) {
  return <section className="card analytics-hourly">
    <h2>시간대별 판매량</h2>
    <ul>{hourly.map(row => <li key={row.hour}>
      <span>{String(row.hour).padStart(2, '0')}시</span><strong>{quantity(row.quantity)}</strong>
    </li>)}</ul>
  </section>;
}

export default function Dashboard() {
  const [demo, setDemo] = useState(true);
  return <>
    <div className="page-title"><h1>매출 분석</h1></div>
    <div className="card sales-source" role="group" aria-label="매출 데이터">
      <button className={demo ? undefined : 'secondary'} aria-pressed={demo} onClick={() => setDemo(true)}>가상 판매 30일</button>
      <button className={demo ? 'secondary' : undefined} aria-pressed={!demo} onClick={() => setDemo(false)}>POS 주문</button>
    </div>
    <SalesAnalysis key={String(demo)} demo={demo}/>
  </>;
}

function SalesAnalysis({demo}) {
  const filter = useSalesPeriod(demo ? 30 : 7);
  const {period, error: periodError, today} = filter;
  const [result, setResult] = useState(null);
  const [month, setMonth] = useState(null);
  const monthStart = `${today.slice(0, 7)}-01`;
  const {start, end} = period;
  const query = dateQuery(start, end);

  useEffect(() => {
    const controller = new AbortController();
    if (demo) return;
    api(`/analytics/summary${dateQuery(monthStart, today)}`, {signal: controller.signal})
      .then(summary => { if (!controller.signal.aborted) setMonth({today, amount: summary.total_revenue}); })
      .catch(() => { if (!controller.signal.aborted) setMonth({today, error: true}); });
    return () => controller.abort();
  }, [monthStart, today, demo]);

  useEffect(() => {
    if (periodError) return;
    const controller = new AbortController();
    const options = {signal: controller.signal};
    if (demo) {
      api(`/analytics/demo-month${query}`, options)
        .then(data => { if (!controller.signal.aborted) setResult({query, ...data}); })
        .catch(error => { if (!controller.signal.aborted) setResult({query, error: error.message}); });
      return () => controller.abort();
    }
    Promise.all([api(`/analytics/summary${query}`, options), api(`/analytics/products${query}`, options)])
      .then(([summary, catalog]) => {
        if (!controller.signal.aborted) setResult({query, summary, products: catalog.products});
      })
      .catch(error => { if (!controller.signal.aborted) setResult({query, error: error.message}); });
    return () => controller.abort();
  }, [periodError, query, demo]);

  const current = !periodError && result?.query === query ? result : null;
  const summary = current?.summary;
  const currentMonth = month?.today === today ? month : null;

  return <div className="analytics-page">
    {demo && <p className="muted">최근 30일의 가상 주문입니다. 오늘은 하루 전체를 가정하며 POS 주문과 분리됩니다.
      {current?.coverage && ` (${current.coverage.first_date} ~ ${current.coverage.last_date})`}</p>}
    <SalesPeriod {...filter} label="매출 조회 기간"/>
    {!periodError && (current?.error ? <p role="alert" className="error">{current.error}</p>
      : !summary ? <p role="status">매출을 불러오는 중…</p> : <>
      <div className="analytics-kpis">
        {[
          ['오늘 매출', money(summary.today_revenue)],
          ['선택 기간 총매출', money(summary.total_revenue)],
          ['선택 기간 판매 수량', quantity(summary.total_quantity)],
          ['선택 기간 완료 주문 수', orders(summary.order_count)],
        ].map(([label, value]) => <section className="card" key={label}><p>{label}</p><strong>{value}</strong></section>)}
      </div>
      <div className="analytics-context muted">
        <span>{demo ? '최근 30일 중 이번 달 매출' : '이번 달 누적'} <strong>{demo ? money(summary.month_revenue) : !currentMonth ? '조회 중…' : currentMonth.error ? '조회 실패' : money(currentMonth.amount)}</strong></span>
      </div>
      <DailyTrend key={query} start={start} end={end} revenueRows={summary.daily} demoHistory={demo ? {days: summary.daily, coverage: current.coverage} : null}/>
      {summary.order_count === 0 && <p className="card analytics-empty" role="status">{demo ? '최근 30일 안에서 조회 기간을 선택하세요.' : '선택 기간에 완료 주문이 없습니다.'}</p>}
      {summary.order_count > 0 && <div className="analytics-breakdown">
        {current.products.length > 0 && <PopularProducts key={query} products={current.products}/>}
        {summary.hourly.length > 0 && <HourlySales hourly={summary.hourly}/>}
      </div>}
    </>)}
  </div>;
}
