import React, {useEffect, useRef, useState} from 'react';
import {api} from '../services/api';
import './DetectionCompare.css';

function Result({title, data, result, external=false}) {
  const detections=result?.detections;
  return <section className="card compare-result"><h2>{title}</h2>
    <p className="muted">{external?'OpenAI 이미지 분석 · 위치 추정 · 상품 클래스 변환 없음':'BAKEVISION 빵 8종 · 기존 best.pt'}</p>
    {data&&<div className="compare-image" style={{aspectRatio:`${data.width}/${data.height}`}}>
      <img src={data.image} alt={`${title} 입력 이미지`}/>
      <svg viewBox={`0 0 ${data.width} ${data.height}`} preserveAspectRatio="xMidYMid meet" aria-label={`${title} 바운딩 박스`}>
        {detections?.map((item,i)=>{
          const [x1,y1,x2,y2]=item.box;
          const font=Math.max(14,data.width/45),label=`${item.name} ${(item.confidence*100).toFixed(1)}%`;
          const labelWidth=Math.min(data.width,label.length*font*.75+12);
          const x=Math.max(0,Math.min(x1,data.width-labelWidth));
          const y=Math.max(font+8,Math.min(y1,data.height));
          return <g key={i}><rect className="object-box" x={x1} y={y1} width={x2-x1} height={y2-y1}/>
            <rect x={x} y={y-font-8} width={labelWidth} height={font+8} fill="#171717"/>
            <text x={x+5} y={y-5} fill="white" fontSize={font}>{label}</text></g>;
        })}
      </svg>
    </div>}
    {!data&&<div className="empty">동일한 입력 이미지의 결과를 이곳에 표시합니다.</div>}
    {result?.status==='error'?<p role="alert" className="error">{result.error.message}</p>:null}
    {external&&result?.status==='not_requested'&&<p role="status">외부 전송 미선택 · 요청하지 않았습니다.</p>}
    {external&&result?.status==='success'&&<p role="status" className="success">실제 OpenAI API 응답 · {result.model}</p>}
    <p>{result?.status==='success'?`${external?'추정':'탐지'} ${detections.length}개`:'객체 수: —'} · 응답 시간: {result?.elapsed_ms!=null?`${result.elapsed_ms} ms`:'—'}</p>
    {external&&<p className="muted">박스는 언어모델의 위치 추정이며 점수는 모델의 주관적 확신도입니다. YOLO 신뢰도와 직접 비교할 수 없습니다. 결과 미수신은 객체 0개 검출을 뜻하지 않습니다.</p>}
    {detections?.length>0&&<div className="table-scroll"><table><thead><tr><th>객체 이름</th><th>{external?'자기평가 확신도':'탐지 신뢰도'}</th><th>원본 좌표 xyxy</th></tr></thead><tbody>{detections.map((d,i)=><tr key={i}><td>{d.name}</td><td>{(d.confidence*100).toFixed(1)}%</td><td>{d.box.map(v=>v.toFixed(1)).join(', ')}</td></tr>)}</tbody></table></div>}
  </section>;
}

export default function DetectionCompare() {
  const [status,setStatus]=useState(null),[file,setFile]=useState(null),[source,setSource]=useState(''),[result,setResult]=useState(null);
  const [busy,setBusy]=useState(false),[running,setRunning]=useState(false),[error,setError]=useState(''),[confidence,setConfidence]=useState(.25);
  const [consent,setConsent]=useState(false);
  const video=useRef(null),stream=useRef(null),abort=useRef(null),epoch=useRef(0),lock=useRef(false);
  useEffect(()=>{const controller=new AbortController();api('/dev/detection-comparison/status',{signal:controller.signal}).then(setStatus).catch(e=>{if(e.name!=='AbortError')setError(e.message);});return()=>{controller.abort();epoch.current++;abort.current?.abort();stream.current?.getTracks().forEach(t=>t.stop());};},[]);
  useEffect(()=>{if(!file){setSource('');return;}const url=URL.createObjectURL(file);setSource(url);return()=>URL.revokeObjectURL(url);},[file]);
  function stop(){epoch.current++;stream.current?.getTracks().forEach(t=>t.stop());stream.current=null;if(video.current)video.current.srcObject=null;setRunning(false);}
  async function start(){stop();setError('');const token=epoch.current;try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('카메라는 localhost 또는 HTTPS에서 사용할 수 있습니다. 이미지 업로드를 사용하세요.');
    const media=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    if(token!==epoch.current){media.getTracks().forEach(t=>t.stop());return;}
    stream.current=media;video.current.srcObject=media;await video.current.play();setRunning(true);
  }catch(e){if(token===epoch.current){stop();setError(e.name==='NotAllowedError'?'카메라 권한이 거부되었습니다. 이미지 업로드를 사용하세요.':'카메라를 시작하지 못했습니다. 이미지 업로드를 사용하세요.');}}}
  function choose(next){abort.current?.abort();setFile(next);setResult(null);setError('');setConsent(false);}
  function upload(e){const next=e.target.files?.[0];if(!next)return;stop();if(!['image/jpeg','image/png'].includes(next.type)||next.size>10*1024*1024){setError('10MiB 이하 JPG/PNG 파일을 선택하세요.');return;}choose(next);e.target.value='';}
  async function capture(){const v=video.current;if(!v?.videoWidth)return;const token=epoch.current;const canvas=document.createElement('canvas');canvas.width=v.videoWidth;canvas.height=v.videoHeight;canvas.getContext('2d').drawImage(v,0,0);const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.92));if(token!==epoch.current||!blob)return;stop();choose(new File([blob],'camera-frame.jpg',{type:'image/jpeg'}));}
  async function run(){if(!file||lock.current)return;lock.current=true;setBusy(true);setError('');const controller=new AbortController();abort.current=controller;const form=new FormData();form.append('file',file);form.append('confidence',confidence);form.append('external_consent',String(consent));try{const data=await api('/dev/detection-comparison',{method:'POST',body:form,signal:controller.signal});if(!controller.signal.aborted)setResult(data);}catch(e){if(e.name!=='AbortError')setError(e.message);}finally{lock.current=false;if(!controller.signal.aborted)setBusy(false);}}
  return <>
    <div className="page-title"><div><h1>객체탐지 비교</h1><p>개발용 · POS 트레이와 장바구니에 반영되지 않습니다.</p></div></div>
    <section className="card compare-controls"><h2>동일 이미지 비교 테스트</h2>
      <p role="status" className="error">{status?.message||'ETRI 서비스 상태 확인 중 · 외부 전송 비활성화'}</p>
      <p>외부 전송에 동의하고 실행하면 이미지 한 장을 OpenAI에 보냅니다. API 사용료가 발생하며 서버는 자동 재시도하지 않습니다. ETRI 서비스에는 전송하지 않습니다.</p>
      <label className="compare-consent"><input type="checkbox" checked={consent} disabled={busy||!status?.openai?.available} onChange={e=>setConsent(e.target.checked)}/> OpenAI 이미지 전송·API 비용 발생에 동의합니다.</label>
      {!status?.openai?.available&&<p className="muted">백엔드의 OPENAI_API_KEY 설정을 확인하세요. 키는 브라우저로 전달되지 않습니다.</p>}
      <div className="actions"><label className="upload">이미지 선택<input aria-label="비교 이미지 업로드" type="file" accept="image/jpeg,image/png" disabled={busy} onChange={upload}/></label>
        <button className="secondary" onClick={start} disabled={busy||running}>카메라 시작</button>
        <button className="secondary" onClick={capture} disabled={!running||busy}>한 프레임 촬영</button>
        <button className="secondary" onClick={stop} disabled={!running}>카메라 중지</button>
        <label className="compare-confidence">YOLO 신뢰도 <input aria-label="YOLO 비교 신뢰도" type="range" min=".05" max=".8" step=".05" value={confidence} disabled={busy} onChange={e=>setConfidence(Number(e.target.value))}/>{confidence.toFixed(2)}</label>
        <button onClick={run} disabled={!file||busy}>{busy?'비교 분석 중…':consent?'비교 실행 (외부 전송)':'YOLO만 분석'}</button></div>
      <video ref={video} className={`compare-camera ${running?'':'inactive'}`} muted playsInline/>
      {source&&!result&&<img className="compare-source" src={source} alt="선택한 비교 이미지"/>}
      {error&&<p role="alert" className="error">{error}</p>}
      <p className="muted">YOLO: {status?.local_classes?.join(', ')||'기존 빵 8종'}<br/>OpenAI: {status?.openai?.model||'이미지 분석'} · 고정된 빵 상품 클래스가 없는 언어모델 · POS 상품으로 자동 변환하지 않습니다.<br/>ETRI(종료): {status?.class_system||'일반 객체 80종'}</p>
    </section>
    <div className="compare-grid"><Result title="기존 YOLO" data={result} result={result?.local}/><Result title="OpenAI 이미지 분석 · 위치 추정" data={result} result={result?.external} external/></div>
    <p className="muted">두 패널은 동일한 EXIF 보정 이미지·원본 픽셀 좌표를 사용합니다. YOLO 시간은 모델 최초 로드·추론을 포함할 수 있으며 브라우저 왕복 시간은 제외합니다. 정답 라벨이 없어 정확도를 계산하지 않습니다.</p>
  </>;
}
