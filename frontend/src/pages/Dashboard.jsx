import React, {useEffect, useState} from 'react';
import {Bar, BarChart, CartesianGrid, Rectangle, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {dailySalesPoints, dailyWindow} from '../services/analyticsView';
import {api, dateQuery, money} from '../services/api';
import SalesPeriod, {useSalesPeriod} from '../components/SalesPeriod';
import HourlySales from '../components/HourlySales';
import ReportDialog from '../components/ReportDialog';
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

function DailyTrend({start, end, revenueRows, history}) {
  const [page, setPage] = useState(0);
  const window = dailyWindow(start, end, page, 30);
  const points = dailySalesPoints(window.dates, revenueRows, history);
  const hasMissing = points.some(point => point.revenue === null);
  const hasZero = points.some(point => point.orders === 0);
  const peak = Math.max(0, ...points.map(point => point.revenue ?? 0));
  const hasRevenue = peak > 0;
  const paged = window.hasEarlier || page > 0;

  return <section className="card analytics-daily">
    <div className="card-head">
      <h2>일별 매출 추이</h2>
      {paged ? <span className="analytics-window">{window.start} ~ {window.end}</span>
        : hasRevenue && points.length > 1 && <span className="analytics-high">최고 매출 <b>{money(peak)}</b></span>}
      {paged && <div className="analytics-day-nav">
        <button type="button" className="text" disabled={!window.hasEarlier} onClick={() => setPage(page + 1)}>이전 날짜</button>
        <button type="button" className="text" disabled={page === 0} onClick={() => setPage(page - 1)}>다음 날짜</button>
      </div>}
    </div>
    <div className="analytics-chart">
        <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
          <BarChart data={points} margin={{top: 6, right: 9, left: 0, bottom: 3}}>
            <CartesianGrid stroke="var(--border)" vertical={false}/>
            <XAxis dataKey="date" height={23} axisLine={false} tickLine={false} tickMargin={7} tick={axisTick} minTickGap={10} tickFormatter={date => date.slice(5).replace('-', '/')}/>
            <YAxis width="auto" axisLine={false} tickLine={false} tickMargin={8} tickCount={4} tick={axisTick} allowDecimals={false} tickFormatter={money}
              domain={hasRevenue ? [0, 'auto'] : [0, 1]} ticks={hasRevenue ? undefined : [0]}/>
            <Tooltip filterNull={false} cursor={{fill:'var(--report-tint)'}} content={<DailyTooltip/>}/>
            <Bar dataKey="revenue" name="매출액" maxBarSize={36} isAnimationActive={false}
              shape={({x, y, width, height, payload}) =>
                <Rectangle x={x} y={y} width={width} height={height} radius={[4, 4, 0, 0]}
                  fill={points.length > 1 && payload.revenue === peak ? 'var(--chart-peak)' : 'var(--chart-bar)'}/>}/>
            {points.filter(point => point.revenue === null || point.orders === 0).map(point =>
              <ReferenceDot key={point.date} x={point.date} y={0} r={3} fill="var(--card)" stroke="var(--muted)"
                shape={point.revenue === null ? ({cx, cy}) => <path d={`M ${cx - 4} ${cy} h 8`} stroke="var(--muted)"/> : undefined}/>)}
          </BarChart>
        </ResponsiveContainer>
    </div>
        {(hasZero || hasMissing) && <p className="muted analytics-note">
          {hasZero && '○ 0건 · 기록 범위 내 완료 주문 없음'}
          {hasZero && hasMissing && '　'}
          {hasMissing && '— 기록 없음'}
        </p>}
  </section>;
}

function Ranking({items}) {
  const peak = items[0].quantity || 1;
  return <ol className="analytics-ranks">
    {items.map((item, index) => <li key={item.product_id} className={item.quantity === peak ? 'peak' : ''}>
      <span className="analytics-rank-number">{index+1}</span>
      <span className="analytics-product-name">{item.name}</span>
      <span className="analytics-track" aria-hidden="true"><span style={{width: (item.quantity / peak * 100)+'%'}}/></span>
      <strong>{quantity(item.quantity)}</strong>
      <span className="analytics-revenue">{money(item.revenue)}</span>
    </li>)}
  </ol>;
}

function PopularProducts({products}) {
  const [expanded, setExpanded] = useState(false);
  const ranked = [...products].sort((a,b) => b.quantity-a.quantity || a.product_id-b.product_id);
  return <section className="card analytics-popular">
    <div className="card-head">
      <h2>인기 상품 TOP 5</h2>
      {ranked.length > 5 && <button type="button" className="text analytics-rank-toggle"
        aria-haspopup="dialog" onClick={() => setExpanded(true)}>전체 상품 보기 <span aria-hidden="true">›</span></button>}
    </div>
    <Ranking items={ranked.slice(0, 5)}/>
    {expanded && <ReportDialog title="전체 상품 판매 순위" onClose={() => setExpanded(false)}>
      <Ranking items={ranked}/>
    </ReportDialog>}
  </section>;
}

export default function Dashboard() {
  const filter = useSalesPeriod(30);
  const {period, error: periodError, today} = filter;
  const [result, setResult] = useState(null);
  const query = dateQuery(period.start, period.end);
  useEffect(() => {
    if (periodError) return;
    const controller = new AbortController();
    api(`/analytics/demo-month${query}`, {signal: controller.signal})
      .then(data => { if (!controller.signal.aborted) setResult({query, ...data}); })
      .catch(error => { if (!controller.signal.aborted) setResult({query, error: error.message}); });
    return () => controller.abort();
  }, [periodError, query, today]);

  const current = !periodError && result?.query === query ? result : null;
  const summary = current?.summary;
  return <div className="report-page analytics-page">
    <SalesPeriod title="매출 분석" {...filter} label="매출 조회 기간"/>
    {!periodError && (current?.error ? <p role="alert" className="error">{current.error}</p>
      : !summary ? <p role="status">매출을 불러오는 중…</p> : <>
      <div className="report-stats analytics-kpis">
        {[
          ['오늘 매출', money(summary.today_revenue)],
          ['이번 달 누적', money(summary.month_revenue)],
          ['기간 총매출', money(summary.total_revenue)],
          ['판매 수량', quantity(summary.total_quantity)],
          ['완료 주문', orders(summary.order_count)],
        ].map(([label, value]) => <dl className="card" key={label}><dt>{label}</dt><dd>{value}</dd></dl>)}
      </div>
      <div className="analytics-charts">
        <DailyTrend key={query} start={period.start} end={period.end} revenueRows={summary.daily}
          history={{days:summary.daily, coverage:current.coverage}}/>
        {summary.order_count === 0 ? <p className="card analytics-empty" role="status">선택 기간에 완료 주문이 없습니다.</p>
          : <>
            {current.products.length > 0 && <PopularProducts key={query} products={current.products}/>}
            {summary.hourly.length > 0 && <HourlySales hourly={summary.hourly}/>}
          </>}
      </div>
    </>)}
  </div>;
}
