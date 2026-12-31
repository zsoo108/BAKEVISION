import React,{useEffect,useRef,useState} from 'react';
import POS from './POS';
import SidebarIcon from '../components/SidebarIcon';
import {addTray,removeTray,initialWorkspace,browserStorage,trayStore,WORKSPACE_KEY} from '../services/trayStore';

export default function POSWorkspace({products, recognition}) {
  const [workspace,setWorkspace]=useState(initialWorkspace);
  const [confirmation,setConfirmation]=useState(null),[message,setMessage]=useState(''),[paying,setPaying]=useState(false),[revision,setRevision]=useState(0);
  const cancelButton=useRef(null),operation=useRef(false);
  useEffect(()=>{try{browserStorage.setItem(WORKSPACE_KEY,JSON.stringify(workspace));}catch{setMessage('트레이 목록 저장에 실패했습니다. 새로고침 시 복원되지 않을 수 있습니다.');}},[workspace]);
  useEffect(()=>{if(confirmation)cancelButton.current?.focus();},[confirmation]);
  const active=workspace.trays.find(t=>t.id===workspace.activeId),full=workspace.trays.length>=2;
  function request(type,id) {
    if(paying)return;
    if(trayStore.pending(id)){setMessage('결제 결과 확인이 필요한 트레이입니다. 동일 거래를 재시도한 뒤 닫거나 초기화하세요.');return;}
    if(type==='close'&&workspace.trays.length===1)return;
    const draft=trayStore.read(id);
    if(draft.cart?.length || draft.preview?.duplicateReview){setConfirmation({type,id});return;}
    perform(type,id);
  }
  async function perform(type,id){
    if(operation.current)return;operation.current=true;setPaying(true);
    const warning=await trayStore.clear(id);
    operation.current=false;setPaying(false);
    if(warning){setMessage(warning);return;}
    if(type==='close')setWorkspace(w=>removeTray(w,id));else setRevision(r=>r+1);
    setConfirmation(null);setMessage('');
  }
  function add(){if(full||paying)return;setWorkspace(w=>addTray(w,crypto.randomUUID()));setMessage('');}
  function select(id){if(paying)return;setWorkspace(w=>({...w,activeId:id}));setMessage('');}
  return <>
    <div className="page-title pos-title">
      <div className="pos-heading">
        <h1>POS 계산</h1>
        <div className="tray-tabs" role="tablist" aria-label="트레이 선택">
          {workspace.trays.map(tray => <div className={`tray-tab ${tray.id===active.id?'selected':''}`} key={tray.id}>
            <button role="tab" id={`tab-${tray.id}`} aria-selected={tray.id===active.id} aria-controls="tray-panel"
              disabled={paying} onClick={()=>select(tray.id)} onKeyDown={event=>{
                if(event.key!=='ArrowRight' && event.key!=='ArrowLeft')return;
                event.preventDefault();
                const other=workspace.trays.find(item=>item.id!==tray.id);
                if(other){
                  select(other.id);
                  document.getElementById(`tab-${other.id}`)?.focus();
                }
              }}>트레이 {tray.number}</button>
            <button className="close-tray" aria-label={`트레이 ${tray.number} 닫기`}
              title={workspace.trays.length===1?'마지막 트레이는 닫을 수 없습니다.':`트레이 ${tray.number} 닫기`}
              disabled={paying || workspace.trays.length===1} onClick={()=>request('close',tray.id)}>
              <SidebarIcon name="x"/>
            </button>
          </div>)}
        </div>
      </div>
      <div className="tray-actions">
        <span id="tray-limit" className="muted" role="status">{workspace.trays.length}/2 트레이</span>
        <button className="secondary" disabled={paying} onClick={()=>request('reset',active.id)}>현재 트레이 초기화</button>
        <span title={full?'최대 2개의 트레이만 사용할 수 있습니다.':'새 트레이 추가'}>
          <button className="add-tray" aria-label="새 트레이 추가" title={full?'최대 2개의 트레이만 사용할 수 있습니다.':'새 트레이 추가'}
            aria-describedby={full?'tray-limit':undefined} disabled={full || paying} onClick={add}><SidebarIcon name="plus"/></button>
        </span>
      </div>
    </div>
    {message&&<p role="alert" className="error">{message}</p>}
    <div inert={paying?true:undefined} role="tabpanel" id="tray-panel" aria-labelledby={`tab-${active.id}`}><POS key={`${active.id}-${revision}`} products={products} recognitionModes={recognition} trayId={active.id} onPayingChange={setPaying}/></div>
    {confirmation&&<div className="dialog-backdrop"><section className="confirm-dialog card" role="alertdialog" aria-modal="true" aria-labelledby="confirm-title" aria-describedby="confirm-description" onKeyDown={e=>{if(e.key==='Escape')setConfirmation(null);if(e.key==='Tab'){e.preventDefault();const buttons=[...e.currentTarget.querySelectorAll('button')];const index=buttons.indexOf(document.activeElement);buttons[(index+(e.shiftKey?-1:1)+buttons.length)%buttons.length]?.focus();}}}><h2 id="confirm-title">{confirmation.type==='close'?'트레이를 닫을까요?':'현재 트레이를 초기화할까요?'}</h2><p id="confirm-description">미결제 상품과 인식 결과가 제거됩니다. 다른 트레이와 저장된 판매 기록은 유지됩니다.</p><div className="actions"><button disabled={paying} ref={cancelButton} className="secondary" onClick={()=>setConfirmation(null)}>취소</button><button disabled={paying} onClick={()=>perform(confirmation.type,confirmation.id)}>{confirmation.type==='close'?'닫기 확정':'초기화 확정'}</button></div></section></div>}
  </>;
}
