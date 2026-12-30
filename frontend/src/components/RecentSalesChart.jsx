import React,{useEffect,useState} from 'react';
import {api,dateQuery} from '../services/api';
import {salesDates,salesPoints,weeklyColors,weeklyBarColors} from '../services/forecastView';
import './RecentSalesChart.css';
const quantity=value=>Number(value).toLocaleString('ko-KR');

const weekday=new Intl.DateTimeFormat('ko-KR',{weekday:'short',timeZone:'UTC'});

export default function RecentSalesChart({products,date,setDate}){
  const [selected,setSelected]=useState('');
  const [response,setResponse]=useState(null);
  useEffect(()=>{
    if(!date)return;
    const controller=new AbortController();
    const dates=salesDates(date);
    const query=dateQuery(dates[0],dates[6]);
    api(`/analytics/sales-history${query}`,{signal:controller.signal})
      .then(history=>{if(!controller.signal.aborted)setResponse({date,dates,history});})
      .catch(e=>{if(!controller.signal.aborted)setResponse({date,error:e.message});});
    return()=>controller.abort();
  },[date]);
  const current=response?.date===date?response:null;
  const error=current?.error;
  const points=current?.history?salesPoints(current.dates,current.history,selected):[];
  const peak=Math.max(1,...points.map(point=>point.value));
  const magnitude=10**Math.floor(Math.log10(peak/4));
  const step=Math.max(1,Math.ceil(peak/4/magnitude)*magnitude);
  const colors=weeklyBarColors(points);
  return <section className="card recent-sales">
    <h2>최근 7일 요일별 판매량</h2>
    <p className="muted">기준일 포함 7일간의 POS 완료 주문</p>
    <div className="recent-sales-filters">
      <label>판매량 기준일<input type="date" value={date} onChange={e=>setDate(e.target.value)}/></label>
      <label>판매량 상품<select value={selected} onChange={e=>setSelected(e.target.value)}>
        <option value="">전체 상품</option>
        {products.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
      </select></label>
    </div>
    {points.length?<>
      <div className="sales-chart-scroll" tabIndex={0} role="region" aria-label="7일 세로 막대그래프">
        <div className="sales-chart">
          <p className="sales-axis-title muted">판매 수량 (개)</p>
          <div className="sales-chart-grid" aria-hidden="true">{[4,3,2,1,0].map(tick=><div key={tick} style={{top:`${(4-tick)*25}%`}}><span>{quantity(tick*step)}</span></div>)}</div>
          <ol className="sales-bars">{points.map((point,index)=><li key={point.date}>
            <span className="sales-column">{point.value===null?<small className="muted">기록 없음</small>:point.orderCount===0?<small className="muted">0건</small>:<span className="sales-bar" style={{height:`${point.value/(step*4)*100}%`,backgroundColor:colors[index]}}>
              <strong title={`${quantity(point.value)}개`}>{quantity(point.value)}<span className="sales-value-unit">개</span></strong>
            </span>}</span>
            <time dateTime={point.date}>{Number(point.date.slice(5,7))}/{Number(point.date.slice(8,10))}({weekday.format(new Date(point.date+'T00:00:00Z'))})</time>
          </li>)}</ol>
        </div>
      </div>
      <ul className="sales-legend">{['판매량 1위','판매량 2위','기타 날짜'].map((label,index)=><li key={label}><span style={{backgroundColor:weeklyColors[index]}}/>{label}</li>)}</ul>
      <p className="muted">0개는 선택 상품의 판매 없음, 0건은 기록 범위 내 완료 주문 없음, 기록 없음은 기록 범위 밖입니다.</p>
      {!points.some(point=>point.orderCount>0)&&<p className="sales-empty">이 기간에 완료 주문 기록이 없습니다.</p>}
    </>:<p className="sales-empty" role="status">{error||(date?'판매 기록을 조회하는 중입니다…':'기준일을 선택하세요.')}</p>}
  </section>;
}

