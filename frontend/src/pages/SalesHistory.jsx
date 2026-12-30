import React, {useEffect, useRef, useState} from 'react';
import SalesPeriod, {useSalesPeriod} from '../components/SalesPeriod';
import {api, dateQuery, money} from '../services/api';
import './SalesHistory.css';

const pageSize = 25;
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
  return <section className="card sales-history-summary" aria-label="조회 기간 판매 요약">
    {summary ? <dl className="sales-history-metrics">
      <div className="sales-history-revenue"><dt>총 판매금액</dt><dd>{money(summary.total_revenue)}</dd></div>
      <div><dt>총 판매 수량</dt><dd>{quantity(summary.total_quantity)}</dd></div>
      <div><dt>완료 주문 수</dt><dd>{number.format(summary.order_count)}건</dd></div>
    </dl> : result?.error ? <p role="alert" className="error">판매 요약 조회 실패 · {result.error}</p>
      : <p role="status" className="muted">판매 요약을 불러오는 중…</p>}
  </section>;
}

function PaymentTime({value}) {
  const timestamp = new Date(value);
  return <time dateTime={value}><span>{date.format(timestamp)}</span><span>{time.format(timestamp)}</span></time>;
}

function PaymentStatus({status}) {
  return <span className="sales-history-status">{['paid_simulated', 'generated'].includes(status) ? '판매 완료' : '상태 확인 필요'}</span>;
}

function OrderDetail({id, onClose}) {
  const heading = useRef(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    heading.current.focus();
    api(`/sales/orders/${id}`, {signal: controller.signal})
      .then(order => { if (!controller.signal.aborted) setResult({order}); })
      .catch(error => { if (!controller.signal.aborted) setResult({error: error.message}); });
    return () => controller.abort();
  }, [id]);

  const order = result?.order;
  return <section className="card sales-history-detail" id="sales-history-detail" aria-labelledby="sales-history-detail-title">
    <div className="card-head">
      <div>
        <h2 id="sales-history-detail-title" ref={heading} tabIndex={-1}>주문 #{id} 상세</h2>
        {order && <div className="sales-history-detail-meta muted"><PaymentTime value={order.created_at}/><PaymentStatus status={order.status}/></div>}
      </div>
      <button type="button" className="secondary" onClick={onClose}>닫기</button>
    </div>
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
  </section>;
}

function OrdersForPeriod({period}) {
  const [page, setPage] = useState(0);
  const [result, setResult] = useState(null);
  const [selected, setSelected] = useState(null);
  const opener = useRef(null);
  const query = new URLSearchParams({start_date: period.start, end_date: period.end, limit: pageSize, offset: page * pageSize}).toString();

  useEffect(() => {
    const controller = new AbortController();
    api(`/sales/orders?${query}`, {signal: controller.signal})
      .then(data => { if (!controller.signal.aborted) setResult({query, data}); })
      .catch(error => { if (!controller.signal.aborted) setResult({query, error: error.message}); });
    return () => controller.abort();
  }, [query]);

  function moveTo(next) {
    setSelected(null);
    setPage(next);
  }

  const current = result?.query === query ? result : null;
  const data = current?.data;
  const pages = Math.ceil((result?.data?.total ?? 0) / pageSize);

  return <>
    <PeriodTotals start={period.start} end={period.end}/>
    <section className="card sales-history-list" aria-labelledby="sales-history-list-title">
      <div className="card-head">
        <h2 id="sales-history-list-title">주문 목록 {data && <small>{number.format(data.total)}건</small>}</h2>
        <span className="muted">최근 주문순</span>
      </div>
      {current?.error ? <p role="alert" className="error">{current.error}</p>
        : !data ? <p role="status" className="muted">주문을 불러오는 중…</p>
        : data.orders.length === 0 ? <p className="muted">선택한 기간에 판매 내역이 없습니다.</p>
        : <table role="table" className="sales-history-table sales-history-orders">
          <thead role="rowgroup"><tr role="row">
            <th role="columnheader" scope="col">주문 번호</th><th role="columnheader" scope="col">결제 일시</th>
            <th role="columnheader" scope="col">총 판매 수량</th><th role="columnheader" scope="col">결제 금액</th>
            <th role="columnheader" scope="col">결제 상태</th><th role="columnheader" scope="col">상세 보기</th>
          </tr></thead>
          <tbody role="rowgroup">{data.orders.map(order => <tr key={order.id} role="row">
            <th role="rowheader" scope="row">#{order.id}</th>
            <td role="cell" className="sales-history-time"><PaymentTime value={order.created_at}/></td>
            <td role="cell" className="sales-history-quantity"><span className="sales-history-mobile-label" aria-hidden="true">수량</span>{quantity(order.total_quantity)}</td>
            <td role="cell" className="sales-history-amount"><span className="sales-history-mobile-label" aria-hidden="true">금액</span><strong>{money(order.total_amount)}</strong></td>
            <td role="cell" className="sales-history-state"><PaymentStatus status={order.status}/></td>
            <td role="cell" className="sales-history-action"><button type="button" className="secondary"
              aria-label={`주문 #${order.id} 상세 보기`} aria-expanded={selected === order.id}
              aria-controls={selected === order.id ? 'sales-history-detail' : undefined}
              onClick={event => { opener.current = event.currentTarget; setSelected(order.id); }}>상세 보기</button></td>
          </tr>)}</tbody>
        </table>}
      {pages > 1 && <nav className="sales-history-pagination" aria-label="주문 목록 페이지">
        <button type="button" className="secondary" disabled={page === 0 || !current} onClick={() => moveTo(page - 1)}>이전</button>
        <span aria-live="polite">{page + 1} / {pages}</span>
        <button type="button" className="secondary" disabled={page + 1 >= pages || !current} onClick={() => moveTo(page + 1)}>다음</button>
      </nav>}
    </section>
    {selected !== null && <OrderDetail key={selected} id={selected} onClose={() => {
      setSelected(null);
      opener.current?.focus();
    }}/>}
  </>;
}

export default function SalesHistory() {
  const filter = useSalesPeriod(30);
  const {start, end} = filter.period;
  return <div className="sales-history-page">
    <div className="page-title"><h1>판매 내역</h1></div>
    <SalesPeriod {...filter} label="판매 내역 조회 기간"/>
    {!filter.error && <OrdersForPeriod key={`${start}/${end}`} period={filter.period}/>}
  </div>;
}
