import React, {useEffect, useLayoutEffect, useRef, useState} from 'react';
import {api, post} from '../services/api';
import {ProductImage} from '../components/ProductPicker';
import ReportDialog from '../components/ReportDialog';
import '../components/SalesPeriod.css';
import './Inventory.css';

const units = value => value.toLocaleString('ko-KR') + '개';
const time = value => value ? value.slice(11, 16) : '–';
const status = row => !row.produced ? '미등록' : !row.today_remaining ? '품절' : row.today_remaining <= 5 ? '부족' : '판매 중';
const sum = (items, field) => items.reduce((n, item) => n + item[field], 0);

function Product({row}) {
  return <span className="stock-name"><ProductImage product={row} className="stock-photo"/>{row.name}</span>;
}

function Quantity({label, value, onChange, max=9999, focus=false}) {
  return <input type="number" min="0" max={max} step="1" inputMode="numeric"
    aria-label={label} autoFocus={focus} placeholder="0" value={value ?? ''}
    onFocus={event => event.target.select()} onChange={event => onChange(event.target.value)}/>;
}

function StockDialog({draft, onDismiss, onSaved, refresh}) {
  const {data, kind} = draft;
  const closing = kind === 'close';
  const [values, setValues] = useState({});
  const [saving, setSaving] = useState(false);
  const [review, setReview] = useState(false);
  const [error, setError] = useState('');
  const [stale, setStale] = useState(false);
  const key = useRef(null);
  const busy = useRef(false);
  const rows = closing ? data.items.filter(row => row.tracked) : data.items;
  const items = rows.map(({product_id, remaining}) => {
    const v = values[product_id] || {};
    return closing
      ? {product_id, remaining, donated:Number(v.donated || 0), carry_out:Number(v.carry_out || 0)}
      : {product_id, quantity:Number(v.quantity || 0), sell_by:v.sell_by || data.date};
  });
  const changes = closing ? items : items.filter(row => row.quantity > 0);
  const waste = item => item.remaining - item.donated - item.carry_out;
  const expired = closing && items.some((item,i) => item.carry_out > rows[i].carry_limit);
  const over = closing && (expired || items.some(item => waste(item) < 0));
  const total = closing ? sum(items,'remaining') : sum(items,'quantity');
  const donated = closing && sum(items,'donated');
  const carry = closing && sum(items,'carry_out');
  const discarded = closing ? total - donated - carry : 0;
  const positive = rows.filter(row => row.remaining > 0);
  function edit(id, field, value) {
    setValues(prev => ({...prev, [id]: {...prev[id], [field]:value}}));
    setError('');
    key.current = null;
  }
  function close() {
    if (!busy.current) {
      onDismiss();
      refresh();
    }
  }
  async function save(event) {
    event.preventDefault();
    if (!changes.length || busy.current || over || stale) return;
    if (closing && !review) { setReview(true); return; }
    busy.current = true;
    setSaving(true);
    setError('');
    // A retry of the same submission must not register the batch twice.
    key.current ??= crypto.randomUUID();
    try {
      const next = await post('/inventory/' + kind, {
        date:data.date, idempotency_key:key.current, items:changes
      });
      onSaved(next);
    } catch (err) {
      setError(err.message);
      setStale(['inventory_changed','inventory_date','inventory_closed','carry_expired'].includes(err.code));
    } finally {
      busy.current = false;
      setSaving(false);
    }
  }
  const title = closing ? (review ? '마감을 확정할까요?' : '마감 처리') : '생산 등록';
  return <ReportDialog title={title} onClose={close}>
    <form className="stock-form" onSubmit={save}>
      <fieldset disabled={saving || stale}>
        {!closing ? <>
          <p>처음에는 당일 생산분 중 이미 팔린 수량도 포함하세요. 추가 생산은 새로 구운 수량만 입력하세요.</p>
          <div className="batch-grid">
            {[0,1].map(i => <div className="batch-head" key={i}>
              <span>품목</span><span>생산 수량</span><span>판매 기한</span>
            </div>)}
            {rows.map((row,i) => <div className="batch-row" key={row.product_id}>
              <div><Product row={row}/>
                {row.produced > 0 ? <small>추가</small> : row.today_sold > 0 && <small>{row.today_sold}개 판매</small>}
              </div>
              <Quantity label={row.name+' 생산 수량'} focus={i===0} value={values[row.product_id]?.quantity}
                onChange={v => edit(row.product_id, 'quantity', v)}/>
              <input type="date" required min={data.date} aria-label={row.name+' 판매 기한'}
                value={values[row.product_id]?.sell_by ?? data.date}
                disabled={!Number(values[row.product_id]?.quantity)}
                onChange={event => edit(row.product_id,'sell_by',event.target.value)}/>
            </div>)}
          </div>
        </> : review ? <p className="stock-warning">마감 후에는 오늘 결제와 생산 등록을 할 수 없습니다. 이월 수량만 내일 재고에 반영됩니다.</p>
        : positive.length ? <>
          <p>판매 기한이 내일 이후인 빵만 이월할 수 있어요. 기부·이월을 제외한 수량은 폐기로 기록돼요.</p>
          <div className="allocation-grid">
            <div><span>품목</span><span>남음</span><span>기부</span><span>이월 가능</span><span>이월</span><span>폐기</span></div>
            {rows.map((row,i) => row.remaining > 0 && <div key={row.product_id}>
              <Product row={row}/><span>{row.remaining}</span>
              <Quantity max={row.remaining} label={row.name+' 기부'} value={values[row.product_id]?.donated}
                onChange={v => edit(row.product_id,'donated',v)}/>
              <span>{row.carry_limit || '–'}</span>
              {row.carry_limit > 0 ? <Quantity max={row.carry_limit} label={row.name+' 이월'}
                value={values[row.product_id]?.carry_out} onChange={v => edit(row.product_id,'carry_out',v)}/>
                : <span className="muted">–</span>}
              <b>{waste(items[i]) < 0 ? '초과' : waste(items[i])}</b>
            </div>)}
          </div>
        </> : <p>등록한 품목이 모두 판매되어 남은 재고가 없습니다.</p>}
      </fieldset>
      {over ? <p role="alert" className="error">{expired ? '판매 기한을 확인하고 이월 가능한 수량 안에서 입력하세요.' : '기부와 이월 합계가 남은 수량보다 많아요.'}</p>
        : closing ? <div className="stock-summary"><strong>폐기 {units(discarded)}</strong><span>기부 {units(donated)}</span>
          <span>이월 {units(carry)}</span></div> : null}
      {error && <p className="error" role="alert">{error}</p>}
      <footer>
        {stale ? <button type="button" onClick={close}>닫고 새로고침</button> : <>
          <button type="button" className="secondary" disabled={saving} onClick={review ? () => setReview(false) : close}>{review ? '다시 확인' : '취소'}</button>
          <button disabled={saving || over || !changes.length}>{saving ? '저장 중…' : closing ? (review ? '마감 확정' : '마감 내역 확인') : units(total) + ' 등록'}</button>
        </>}
      </footer>
    </form>
  </ReportDialog>;
}

const dateLabel = iso => iso?.replaceAll('-', '.') ?? '기록 없음';

// Keep the two sections independent so more products or production dates
// can be paged without moving the other table out of view.
function StockPanel({title, subtitle, controls, columns, rows, renderRow, capacity=rows.length, carry=false}) {
  const area = useRef(null);
  const [height,setHeight] = useState(0);
  const [page,setPage] = useState(0);
  useLayoutEffect(() => {
    const el = area.current;
    const wide = window.matchMedia('(min-width: 960px)');
    const measure = () => setHeight(wide.matches ? el.clientHeight : 0);
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    wide.addEventListener('change',measure);
    measure();
    return () => { observer.disconnect(); wide.removeEventListener('change',measure); };
  },[]);
  const limit = height ? Math.max(1,Math.floor(height / 21) - 1) : 12;
  const pages = Math.ceil(rows.length / limit);
  const current = Math.max(0,Math.min(page,pages - 1));
  const slice = rows.slice(current*limit,(current+1)*limit);
  const rowSize = height ? Math.min(46, Math.floor(height / (Math.min(limit, capacity) + 1))) : 38;
  return <div className={'card stock-card' + (carry ? ' stock-carry' : '')}>
    <div className="stock-toolbar">
      <h2>{title}<small>{subtitle}</small></h2>
      {controls}
      {pages > 1 && <div className="stock-pages">
        <button type="button" disabled={!current} aria-label={title+' 이전 페이지'} onClick={() => setPage(current-1)}>‹</button>
        <span>{current+1} / {pages}</span>
        <button type="button" disabled={current+1 >= pages} aria-label={title+' 다음 페이지'} onClick={() => setPage(current+1)}>›</button>
      </div>}
    </div>
    <div className="stock-scroll" ref={area}>
      <table className={'stock-table' + (slice.length >= Math.min(limit,capacity) ? ' full' : '')}
        style={{'--stock-row':rowSize+'px'}} aria-label={title}>
        <thead><tr>{columns.map(col => <th key={col} scope="col">{col}</th>)}</tr></thead>
        <tbody>{slice.map(renderRow)}</tbody>
      </table>
      {!rows.length && <p className="stock-empty">해당하는 품목이 없습니다.</p>}
    </div>
  </div>;
}

function InventoryTables({data,filter,onFilter}) {
  const {closed,items,carry_batches:batches} = data;
  const rows = closed || filter==='전체' ? items : items.filter(row => status(row)===filter);
  const registered = items.filter(row => closed ? row.tracked : row.produced).length;
  const tabs = ['전체','부족','품절','미등록'];
  const controls = !closed && <div className="stock-tabs" role="group" aria-label="당일 생산 재고 상태">
    {tabs.map(tab => <button key={tab} type="button" aria-pressed={filter===tab} onClick={() => onFilter(tab)}
      title={tab==='부족' ? '1~5개 남은 품목' : undefined}>
      {tab} {tab==='전체' ? items.length : items.filter(row => status(row)===tab).length}
    </button>)}
  </div>;
  return <div className="stock-panels" style={{'--carry-rows':Math.min(batches.length,6), '--daily-rows':items.length+1}}>
    <StockPanel key={data.date+filter+closed} title={closed ? '품목별 마감 내역' : '당일 생산 재고'}
      subtitle={(closed ? '마감 ' : '등록 ') + registered + ' / ' + items.length} controls={controls}
      columns={closed ? ['품목','전일 이월','생산','판매','폐기','기부','다음 날 이월'] : ['품목','생산','판매','남은 수량','상태']}
      capacity={items.length} rows={rows} renderRow={row => <tr key={row.product_id}>
        <th scope="row"><Product row={row}/></th>
        {closed && <td>{row.carry_in || '–'}</td>}
        <td>{row.produced || '–'}</td>
        <td>{closed ? row.sold : row.today_sold}</td>
        {closed ? <><td>{row.discarded || '–'}</td><td>{row.donated || '–'}</td><td>{row.carry_out || '–'}</td></> : <>
          <td className="stock-remaining">{row.today_remaining == null ? '–' : units(row.today_remaining)}</td>
          <td><span className="stock-status" data-status={status(row)}>{status(row)}</span></td>
        </>}
      </tr>}/>
    {batches.length > 0 && <StockPanel carry key={data.date} title="이월 재고"
      subtitle={new Set(batches.map(row => row.product_id)).size+'품목 · '+units(sum(batches,'quantity'))}
      columns={['품목','생산일','판매 기한','이월 수량','판매',closed ? '마감 전 잔량' : '남은 수량']}
      rows={batches} renderRow={(row,i) => <tr key={row.product_id+'-'+row.produced_on+'-'+row.sell_by+'-'+i}>
        <th scope="row"><Product row={row}/></th>
        <td>{dateLabel(row.produced_on)}</td>
        <td className={row.sell_by === data.date && row.remaining ? 'stock-last-day' : ''}>
          {row.sell_by === data.today && !closed ? '오늘까지' : (row.sell_by ? dateLabel(row.sell_by) : '기한 확인 필요')}
        </td>
        <td>{row.quantity}</td><td>{row.sold}</td>
        <td className="stock-remaining">{units(closed ? row.quantity-row.sold : row.remaining)}</td>
      </tr>}/>}
  </div>;
}

export default function Inventory() {
  const [data,setData] = useState(null);
  const [date,setDate] = useState('');
  const [filter,setFilter] = useState('전체');
  const [draft,setDraft] = useState(null);
  const [error,setError] = useState('');
  const [revision,setRevision] = useState(0);
  const refresh = () => setRevision(v => v+1);

  useEffect(() => {
    if (draft) return;
    let controller;
    async function load() {
      controller?.abort();
      controller = new AbortController();
      const {signal} = controller;
      try {
        const current = await api('/inventory' + (date ? '?date='+date : ''), {signal});
        if (!signal.aborted) { setData(current); setError(''); }
      } catch (e) { if (!signal.aborted) setError(e.message); }
    }
    load();
    const timer = setInterval(load, 30000);
    window.addEventListener('focus',load);
    return () => {controller?.abort();clearInterval(timer);window.removeEventListener('focus',load);};
  }, [date, draft, revision]);
  function selectDay(value) {
    if (!value || value === data.today) value = '';
    if (value === date) return;
    setFilter('전체');
    setDate(value);
    setData(null);
  }
  function saved(next) {
    setData(next);
    setDraft(null);
    setFilter('전체');
  }
  if (!data || error) return <section><h1>재고 관리</h1>
    {error ? <p role="alert" className="error">{error} <button onClick={refresh}>다시 연결</button></p>
      : <p role="status">재고를 불러오는 중…</p>}</section>;
  const {items,totals,closed} = data;
  const writable = !closed && data.date === data.today;
  const tracked = items.filter(row => row.tracked).length;

  const trackedSold = sum(items.filter(row => row.tracked),'sold');
  const hasOtherSales = trackedSold !== totals.sold;
  const stats = closed
    ? [[hasOtherSales ? '등록 품목 판매' : '판매 수량',units(trackedSold)],['폐기 수량',units(totals.discarded)],['폐기율',totals.discard_rate+'%'],['기부',units(totals.donated)],['내일 이월',units(totals.carry_out)]]
    : [['전일 이월',units(totals.carry_in)],[date ? '당일 생산' : '오늘 생산',units(totals.produced)],[hasOtherSales ? '등록 품목 판매' : '판매 수량',units(trackedSold)],['남은 수량',tracked ? units(totals.remaining) : '–']];
  return <section className={'report-page inventory' + (data.carry_batches.length ? ' has-carry' : '')}>
    <div className="report-heading">
      <h1>재고 관리</h1>
      <div className="stock-tools">
        <input type="date" value={data.date} max={data.today} aria-label="재고 조회 날짜"
          onChange={e => selectDay(e.target.value)}/>
        {date && <button className="secondary" onClick={() => selectDay('')}>오늘</button>}
        {closed && <strong>{time(data.closed_at)} 마감 완료</strong>}
        {writable && <>
          <button className="stock-primary" onClick={() => setDraft({data,kind:'production'})}>+ 생산 등록</button>
          <button className="secondary" disabled={!tracked} onClick={() => setDraft({data,kind:'close'})}>마감 처리</button>
        </>}
      </div>
    </div>
    <div className={'report-stats stock-stats' + (closed ? ' closed' : '')}>
      {stats.map(([label,value],index) => <dl key={label} className={'card' + (index===stats.length-1 ? ' report-total' : '')}>
        <dt>{label}</dt><dd>{value}</dd></dl>)}
    </div>
    <InventoryTables data={data} filter={filter} onFilter={setFilter}/>
    {draft && <StockDialog draft={draft} onDismiss={() => setDraft(null)} onSaved={saved} refresh={refresh}/>}
  </section>;
}
