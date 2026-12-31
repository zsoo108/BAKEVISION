import React, { useEffect, useState } from 'react';
import { NavLink, Route, Routes } from 'react-router-dom';
import { api } from './services/api';
import POSWorkspace from './pages/POSWorkspace';
import SidebarIcon from './components/SidebarIcon';
import {ThemeButton} from './components/Theme';
import SalesHistory from './pages/SalesHistory';
import Inventory from './pages/Inventory';
import Dashboard from './pages/Dashboard';
import Forecast from './pages/Forecast';
import DetectionCompare from './pages/DetectionCompare';
export default function App() {
  const [now,setNow]=useState(new Date());
  useEffect(()=>{const timer=setInterval(()=>setNow(new Date()),1000);return()=>clearInterval(timer);},[]);
  const [products, setProducts] = useState([]), [error, setError] = useState('');
  const [recognition, setRecognition] = useState(null);
  async function load() {
    try {
      const catalog = await api('/products');
      setProducts(catalog.products);
      setRecognition(catalog.recognition);
      setError('');
    } catch (e) { setError(e.message); }
  }
  useEffect(() => { load(); }, []);
  return <div className="shell">
  <header className="app-header"><div className="header-brand"><div className="logo-mark"><SidebarIcon name="scan-line"/></div><div className="brand-wordmark"><strong>BAKEVISION</strong><span>AI BAKERY POS</span></div></div><div className="header-tools"><time dateTime={now.toISOString()}>{new Intl.DateTimeFormat('ko-KR',{dateStyle:'medium',timeStyle:'short',timeZone:'Asia/Seoul'}).format(now)}</time><ThemeButton/></div></header>
  <aside className="sidebar"><NavLink end to="/"><SidebarIcon name="scan-line"/> POS 계산</NavLink><NavLink to="/sales"><SidebarIcon name="receipt-text"/> 판매 내역</NavLink><NavLink to="/inventory"><SidebarIcon name="package"/> 재고 관리</NavLink><NavLink to="/analytics"><SidebarIcon name="chart-column"/> 매출 분석</NavLink><NavLink to="/forecast"><SidebarIcon name="chart-no-axes-combined"/> 내일 판매 예측</NavLink></aside><main>{error&&<div role="alert" className="error">{error} <button onClick={load}>다시 연결</button></div>}<Routes><Route path="/" element={<POSWorkspace products={products} recognition={recognition}/>}/><Route path="/sales" element={<SalesHistory/>}/><Route path="/inventory" element={<Inventory/>}/><Route path="/analytics" element={<Dashboard/>}/><Route path="/forecast" element={<Forecast/>}/><Route path="/dev/detection-compare" element={<DetectionCompare/>}/><Route path="*" element={<p>페이지를 찾을 수 없습니다.</p>}/></Routes></main></div>;
}
