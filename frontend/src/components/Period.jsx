import React from 'react';
export default function Period({start,end,setStart,setEnd}) { return <div className="period"><label>시작일<input type="date" value={start} onChange={e=>setStart(e.target.value)}/></label><label>종료일<input type="date" value={end} onChange={e=>setEnd(e.target.value)}/></label><span>서울 시간 기준</span></div>; }
