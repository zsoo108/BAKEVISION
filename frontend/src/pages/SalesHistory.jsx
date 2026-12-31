import React, {useEffect, useLayoutEffect, useRef, useState} from 'react';
import SalesPeriod, {useSalesPeriod} from '../components/SalesPeriod';
import {api, dateQuery, money} from '../services/api';
import ReportDialog from '../components/ReportDialog';
import {orderPage, orderPageSize, ORDER_HEADER, ORDER_ROW} from '../services/analyticsView';
import './SalesHistory.css';

const number = new Intl.NumberFormat('ko-KR');
const date = new Intl.DateTimeFormat('ko-KR', {timeZone: 'Asia/Seoul', dateStyle: 'medium'});
const time = new Intl.DateTimeFormat('ko-KR', {timeZone: 'Asia/Seoul', timeStyle: 'short', hourCycle: 'h23'});
const quantity = value => `${number.format(value)}개`;

function PeriodTotals({start, end}) {
  const [result, setResult] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    api(`/analytics/demo-month${dateQuery(start, end)}`, {signal: controller.signal})
      .then(({summary}) => { if (!controller.signal.aborted) setResult({summary}); })
      .catch(error => { if (!controller.signal.aborted) setResult({error: error.message}); });
    return () => controller.abort();
  }, [start, end]);

  const summary = result?.summary;
  return <section className="report-stats sales-history-summary" aria-label="조회 기간 판매 요약">
    {summary ? <>
      <dl className="card report-total"><dt>총 판매금액</dt><dd>{money(summary.total_revenue)}</dd></dl>
      <dl className="card"><dt>총 판매 수량</dt><dd>{quantity(summary.total_quantity)}</dd></dl>
      <dl className="card"><dt>완료 주문 수</dt><dd>{number.format(summary.order_count)}건</dd></dl>
    </> : result?.error ? <p role="alert" className="error">판매 요약 조회 실패 · {result.error}</p>
      : <p role="status" className="muted">판매 요약을 불러오는 중…</p>}
  </section>;
}

function PaymentTime({value}) {
  const timestamp = new Date(value);
  return <time dateTime={value}><span>{date.format(timestamp)}</span><span>{time.format(timestamp)}</span></time>;
}

function PaymentStatus({status}) {
  const paid = ['paid_simulated', 'generated'].includes(status);
  return <span className="sales-history-status" data-paid={paid}>{paid ? '판매 완료' : '상태 확인 필요'}</span>;
}

function OrderDetail({id, onClose}) {
  const [result, setResult] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    api(`/sales/orders/${id}`, {signal: controller.signal})
      .then(order => { if (!controller.signal.aborted) setResult({order}); })
      .catch(error => { if (!controller.signal.aborted) setResult({error: error.message}); });
    return () => controller.abort();
  }, [id]);

  const order = result?.order;
  return <ReportDialog title={'주문 #' + id + ' 상세'} onClose={onClose}>
    {order && <div className="sales-history-detail-meta muted">
      <PaymentTime value={order.created_at}/><PaymentStatus status={order.status}/>
    </div>}
    {result?.error ? <p role="alert" className="error">{result.error}</p>
      : !order ? <p role="status" className="muted">주문 상세를 불러오는 중…</p> : <>
        <table className="sales-history-table sales-history-items">
          <thead><tr><th scope="col">상품</th><th scope="col">수량</th><th scope="col">판매 단가</th><th scope="col">상품 금액</th></tr></thead>
          <tbody>{order.items.map(item => <tr key={item.product_id}>
            <th scope="row">{item.name}</th>
            <td>{quantity(item.quantity)}</td>
            <td>{money(item.unit_price)}</td>
            <td>{money(item.subtotal)}</td>
          </tr>)}</tbody>
        </table>
        <p className="sales-history-total"><span>총 결제 금액</span><strong>{money(order.total_amount)}</strong></p>
      </>}
  </ReportDialog>;
}

function useOrderPageSize(viewport) {
  const [size, setSize] = useState(null);
  useLayoutEffect(() => {
    const element = viewport.current;
    const desktop = window.matchMedia('(min-width:960px)');
    const update = () => setSize(desktop.matches ? orderPageSize(element.clientHeight) : 8);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    desktop.addEventListener('change', update);
    return () => {
      observer.disconnect();
      desktop.removeEventListener('change', update);
    };
  }, [viewport]);
  return size;
}

function Pagination({page, pages, loading, moveTo}) {
  if (pages <= 1) return null;
  const start = Math.max(0, Math.min(page-2, pages-5));
  return <nav className="sales-history-pagination" aria-label="주문 목록 페이지">
    <button type="button" className="text" disabled={!page || loading} onClick={() => moveTo(0)}>처음</button>
    <button type="button" className="text" aria-label="이전 페이지" disabled={!page || loading} onClick={() => moveTo(page-1)}>‹</button>
    {Array.from({length:Math.min(5,pages)}, (_,i) => start+i).map(index =>
      <button key={index} type="button" className={index === page ? undefined : 'text'}
        aria-current={index === page ? 'page' : undefined} aria-label={index+1 + '페이지'}
        disabled={loading} onClick={() => moveTo(index)}>{index+1}</button>)}
    <button type="button" className="text" aria-label="다음 페이지" disabled={page+1 >= pages || loading} onClick={() => moveTo(page+1)}>›</button>
    <button type="button" className="text" disabled={page+1 >= pages || loading} onClick={() => moveTo(pages-1)}>끝</button>
  </nav>;
}

function OrdersForPeriod({period}) {
  const viewport = useRef(null);
  const pageSize = useOrderPageSize(viewport);
  const [anchor, setAnchor] = useState(0);
  const [result, setResult] = useState(null);
  const [selected, setSelected] = useState(null);
  const {page, offset, pages} = orderPage(anchor, pageSize, result?.data?.total ?? 0);
  const query = pageSize && new URLSearchParams({start_date:period.start, end_date:period.end, limit:pageSize, offset}).toString();

  useEffect(() => {
    if (!query) return;
    const controller = new AbortController();
    api(`/sales/orders?${query}`, {signal:controller.signal})
      .then(data => { if (!controller.signal.aborted) setResult({query, data}); })
      .catch(error => { if (!controller.signal.aborted) setResult({query, error:error.message}); });
    return () => controller.abort();
  }, [query]);

  const current = result?.query === query ? result : null;
  const data = current?.data;
  return <>
    <PeriodTotals start={period.start} end={period.end}/>
    <section className="card sales-history-list" aria-labelledby="sales-history-list-title">
      <div className="card-head">
        <h2 id="sales-history-list-title">주문 목록 <small aria-live="polite">
          {data?.orders.length > 0 && <>{number.format(offset+1)}–{number.format(offset+data.orders.length)} / {number.format(data.total)}건</>}
        </small></h2>
        <Pagination page={page} pages={pages} loading={!current} moveTo={next => setAnchor(next*pageSize)}/>
      </div>
      <div ref={viewport} className="sales-history-viewport" aria-busy={!current}
        style={{'--row-height':ORDER_ROW+'px', '--head-height':ORDER_HEADER+'px'}}>
      {current?.error ? <p role="alert" className="error">{current.error}</p>
        : !data ? <p role="status" className="muted">주문을 불러오는 중…</p>
        : data.orders.length === 0 ? <p className="muted">선택한 기간에 판매 내역이 없습니다.</p>
        : <table role="table" data-full={data.orders.length === pageSize} className="sales-history-table sales-history-orders">
          <thead role="rowgroup"><tr role="row">
            <th role="columnheader" scope="col">주문 번호</th><th role="columnheader" scope="col" aria-sort="descending">결제 일시 ↓</th>
            <th role="columnheader" scope="col" className="sales-history-product">판매 상품</th>
            <th role="columnheader" scope="col" className="sales-history-quantity">판매 수량</th><th role="columnheader" scope="col" className="sales-history-amount">결제 금액</th>
            <th role="columnheader" scope="col" className="sales-history-state">결제 상태</th><th role="columnheader" scope="col" className="sales-history-action">상세</th>
          </tr></thead>
          <tbody role="rowgroup">{data.orders.map(order => <tr key={order.id} role="row"
            onClick={event => {
              event.currentTarget.querySelector('button').focus({preventScroll:true});
              setSelected(order.id);
            }}>
            <th role="rowheader" scope="row">#{order.id}</th>
            <td role="cell" className="sales-history-time"><PaymentTime value={order.created_at}/></td>
            <td role="cell" className="sales-history-product">{order.items[0]?.name}
              {order.items.length > 1 && <span> 외 {order.items.length-1}종</span>}</td>
            <td role="cell" className="sales-history-quantity"><span className="sales-history-mobile-label" aria-hidden="true">수량</span>{quantity(order.total_quantity)}</td>
            <td role="cell" className="sales-history-amount"><span className="sales-history-mobile-label" aria-hidden="true">금액</span><strong>{money(order.total_amount)}</strong></td>
            <td role="cell" className="sales-history-state"><PaymentStatus status={order.status}/></td>
            <td role="cell" className="sales-history-action"><button type="button" className="text"
              aria-label={`주문 #${order.id} 상세 보기`} aria-haspopup="dialog">보기 <span aria-hidden="true">›</span></button></td>
          </tr>)}</tbody>
        </table>}
      </div>
    </section>
    {selected !== null && <OrderDetail key={selected} id={selected} onClose={() => setSelected(null)}/>}
  </>;
}

export default function SalesHistory() {
  const filter = useSalesPeriod(30);
  const {start, end} = filter.period;
  return <div className="report-page sales-history-page">
    <SalesPeriod title="판매 내역" {...filter} label="판매 내역 조회 기간"/>
    {!filter.error && <OrdersForPeriod key={`${start}/${end}`} period={filter.period}/>}
  </div>;
}
