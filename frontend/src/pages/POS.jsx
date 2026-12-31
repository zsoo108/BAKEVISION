import React, { useEffect, useMemo, useRef, useState } from 'react';
import { api, post, money } from '../services/api';
import { cameraLayout, captureFrame, watchCamera } from '../services/cameraShot';
import { addCartItems, confirmDetection, changeQuantity, parseQuantity, reconcilePhotoCart, replaceCartProduct, needsStaffApproval, needsYoloReview, reviewProduct, resolvePhotoProducts, summarizeDetection, visibleDetections } from '../services/cart';
import ProductPicker, { ProductImage } from '../components/ProductPicker';
import SidebarIcon from '../components/SidebarIcon';
import './posProducts.css';
import {trayKey,trayStore,browserStorage} from '../services/trayStore';
import {exportDetectionCase} from '../services/detectionCase';
import {placePhotoLabels} from '../services/photoLabels';
import {applyDuplicateReview} from '../services/duplicateReview';

function CameraHint({layout, live=false}) {
  if (!layout) return null;
  const labels = ids => live ? '' : ' (' + ids.slice(0,3).map(id=>'#'+id).join('·') +
    (ids.length>3 ? ` 외 ${ids.length-3}개` : '') + ')';
  return <div className="camera-hint">
    {layout.close.length>0 && <p>빵 사이에 틈이 보이도록 띄워 주세요.{labels(layout.close)}</p>}
    {layout.edge.length>0 && <p>빵이 잘리지 않도록 화면 안쪽에 놓아 주세요.{labels(layout.edge)}</p>}
  </div>;
}

// Keep the detector's IDs on the photo even when related candidates are listed together.
function reviewRows(preview) {
  const rows = (preview?.detections ?? []).map((d, i) => ({d, id: d.detection_id ?? i+1}));
  if (!preview?.duplicateReview) return rows;
  const remaining = new Map(rows.map(row => [row.id, row]));
  const ordered = [];
  for (const [index, group] of preview.duplicateReview.groups.entries()) {
    for (const id of [group.parentId, ...group.childIds]) {
      if (remaining.has(id)) ordered.push({...remaining.get(id), group: index+1});
      remaining.delete(id);
    }
  }
  const rest = [...remaining.values()];
  const flagged = row => row.d.classReview || row.d.countReview;
  return [...ordered, ...rest.filter(flagged), ...rest.filter(row=>!flagged(row))];
}

export default function POS(props) {
  const [restored,setRestored]=useState(null);
  useEffect(()=>{let alive=true;trayStore.restore(props.trayId).then(value=>{if(alive)setRestored(value);}).catch(()=>{if(alive)setRestored({warning:'트레이 복원에 실패했습니다. 저장 데이터는 변경하지 않았습니다.'});});return()=>{alive=false;};},[props.trayId]);
  if(!restored)return <div className="card" role="status">트레이 이미지와 장바구니 복원 중…</div>;
  if(!props.products.length)return <div className="card" role="status">판매 상품 목록을 불러오는 중…</div>;
  return <>{restored.warning&&<p role="alert" className="error">{restored.warning}</p>}<POSContent {...props}/></>;
}

function POSContent({products,recognitionModes,trayId,onPayingChange}) {
  const PENDING=trayKey(trayId,'pending');
  const [initial]=useState(()=>trayStore.pending(trayId));
  const onlyAvailable = items => (items ?? []).filter(item => products.some(product => product.id === item.product_id));
  const [draft]=useState(()=>{
    const saved=trayStore.read(trayId);
    return saved.preview ? {...saved,preview:{...saved.preview,manualItems:onlyAvailable(saved.preview.manualItems)}} : saved;
  });
  const [storageWarning,setStorageWarning]=useState('');
  const [saving,setSaving]=useState(false);
  const [{cart, photoItems}, setSale] = useState(() => ({
    cart:onlyAvailable(initial?.items || draft.cart),
    photoItems:onlyAvailable(draft.photoItems),
  }));
  const [pending, setPending] = useState(initial);
  function setCart(update) {
    setSale(sale => ({...sale,cart:typeof update === 'function' ? update(sale.cart) : update}));
  }
  const [running, setRunning] = useState(false), [preview, setPreview] = useState(draft.preview || null);
  const confirmedAnalysis = useRef(draft.preview?.confirmed ? draft.preview : null);
  const [confidence, setConfidence] = useState(draft.confidence ?? .25), [quotedCart, setQuote] = useState(null), [error, setError] = useState(''), [notice, setNotice] = useState('');
  const [paying, setPaying] = useState(false), [detecting, setDetecting] = useState(false);
  const [sourceImage,setSourceImage]=useState(draft.sourceImage || null);
  const [photoMode,setPhotoMode]=useState(draft.photoMode ?? (draft.preview?.trial ? 'dino_clip_trial'
    : draft.preview && draft.preview.engine !== 'dino_clip' ? 'yolo' : 'dino_clip'));
  const [duplicateCheck,setDuplicateCheck]=useState(draft.duplicateCheck ?? !!(draft.preview?.trial && draft.preview.duplicateReview));
  const [highlightId,setHighlightId]=useState(null);
  const [picker, setPicker] = useState(null);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [paymentStep, setPaymentStep] = useState(null);
  const [quantityDrafts, setQuantityDrafts] = useState({});
  const boxControls=useRef(new Map());
  const reviewDialog=useRef(null), focusBox=useRef(null), paymentWarning=useRef(null), finalPayment=useRef(null);
  const [livePreview,setLivePreview]=useState(null);
  const [autoCamera,setAutoCamera]=useState(false);
  const [capturing,setCapturing]=useState(false);
  const captureCanvas=useRef(null);
  const liveFrame=useRef(null), starting=useRef(false);
  const activePreview=running ? livePreview : preview;
  const confirmed=activePreview?.confirmed === true;
  const video = useRef(null), stream = useRef(null), generation = useRef(0), busy = useRef(false), controller = useRef(null), payLock = useRef(false), mounted = useRef(true);
  const confidenceRef = useRef(confidence); confidenceRef.current = confidence;
  const locked = !!pending || paying;
  const dinoPreview=activePreview?.engine === 'dino_clip' ? activePreview : null;
  const reviewPreview=running ? null : activePreview;
  const reviewPhoto=running ? null : (dinoPreview?.image || sourceImage || preview?.image);
  const photo=preview?.photoHidden ? null : reviewPhoto;
  const boxes = visibleDetections(activePreview);
  const yoloCount = recognitionModes?.yolo_class_ids.length;
  const preciseCount = recognitionModes?.photo_candidate_class_ids.length;
  const savedBoxes = running ? visibleDetections(preview) : boxes;
  const manualItems = reviewPreview?.manualItems ?? [];
  const photoAnalyzing = detecting && !running;
  const awaitingCapture = preview?.fromCamera && !preview.confirmed;
  const layout = (running || awaitingCapture) && activePreview
    ? cameraLayout(boxes, activePreview.width, activePreview.height) : null;
  const autoPhoto = reviewPreview?.autoCart === true;
  const reconcilesCart = preview?.autoCart === true || preview?.reconcileCart === true;
  const reviewing = !!reviewPreview;
  const photoFailed = !running && !detecting && !!sourceImage && !preview;
  const cartLocked = locked || autoCamera || awaitingCapture || (reviewing && !confirmed && !reconcilesCart) || photoFailed || photoAnalyzing;
  const invalidCart = cart.some(item => quantityDrafts['cart-' + item.product_id] != null);
  const invalidReview = savedBoxes.some(({ id }) => quantityDrafts['box-' + id] != null) ||
    (preview?.manualItems ?? []).some(item => quantityDrafts['manual-' + item.product_id] != null);
  const quote = quotedCart?.cart === cart ? quotedCart.value : null;
  const totalQuantity = cart.reduce((total, item) => total + item.quantity, 0);
  const previewAmount = cart.reduce((total, item) =>
    total + item.quantity * (products.find(product => product.id === item.product_id)?.price ?? 0), 0);
  const cartPricesReady = cart.every(item => products.some(product => product.id === item.product_id));
  const photoLabels=reviewPreview && reviewPhoto
    ? placePhotoLabels(boxes.map(({ detection, id }) => ({ ...detection, detection_id: id })), reviewPreview.width, reviewPreview.height) : null;
  const resolvedProducts=resolvePhotoProducts(activePreview,products);
  const recognition=useMemo(()=>summarizeDetection(activePreview,products),[activePreview,products]);
  const nextPhotoItems=useMemo(()=>recognition.items.map(({product_id,quantity})=>({product_id,quantity})),[recognition]);
  const photoNeedsSync = !running && reconcilesCart && products.length > 0 && (photoItems.length !== nextPhotoItems.length ||
    nextPhotoItems.some(({product_id,quantity})=>photoItems.find(item=>item.product_id===product_id)?.quantity!==quantity));
  const photoCart = photoNeedsSync ? reconcilePhotoCart(cart, photoItems, nextPhotoItems) : cart;
  const uncheckedBoxes = savedBoxes.flatMap(({detection,id}) => {
    const product=reviewProduct(preview,detection,id,products);
    const low=needsYoloReview(preview,detection,id,product);
    return !product || low || needsStaffApproval(preview,detection,id,product) ? [{id,low,product}] : [];
  });
  const duplicateReview=reviewPreview?.duplicateReview;
  const captureBlocked=locked || (!awaitingCapture && uncheckedBoxes.length>0);
  const cameraReview=reviewPreview?.fromCamera && duplicateReview;
  const conflicts=cameraReview ? reviewPreview.detections.filter(d=>d.classReview).length : 0;
  const countChecks=cameraReview ? reviewPreview.detections.filter(d=>d.countReview).length : 0;
  const excludedSingles=duplicateReview?.singles.filter(({childId})=>reviewPreview.excluded?.[childId]).length ?? 0;
  const reviewBlocked=!!preview?.duplicateReview && uncheckedBoxes.length>0;
  const canPay = !paying && (!!pending || (!autoCamera && !awaitingCapture && !!quote && !!cart.length && cartPricesReady && !photoFailed && !photoAnalyzing &&
    !invalidCart && !invalidReview && !photoNeedsSync && !reviewBlocked));
  const checkoutOpen=paymentStep==='checkout';
  const pendingReviewCount=boxes.filter(({detection,id})=>
    needsStaffApproval(activePreview,detection,id,reviewProduct(activePreview,detection,id,products))).length;
  const confirmationBlock=locked ? '결제 처리 중입니다.'
    : confirmed ? '상품 확정 완료'
    : !boxes.length && !manualItems.length ? '확정할 상품이 없습니다.'
    : !products.length ? '상품 목록을 불러오면 확정할 수 있습니다.'
    : invalidReview ? '수량을 1~99 사이의 정수로 입력하세요.'
    : pendingReviewCount ? '검토 필요 후보를 승인하거나 제외하세요.'
    : !resolvedProducts ? (recognition.unresolved
      ? (running ? '확인 필요 상품을 수정하세요.' : '확인 필요 상품의 품목을 선택하세요.')
      : '상품별 수량은 최대 99개까지 확정할 수 있습니다.')
    : '';
  useEffect(()=>{
    let active=true;setSaving(true);
    trayStore.save(trayId,{cart,photoItems,preview,confidence,sourceImage,photoMode,duplicateCheck}).then(warning=>{if(active){setStorageWarning(warning);setSaving(false);}});
    return()=>{active=false;};
  },[trayId,cart,photoItems,preview,confidence,sourceImage,photoMode,duplicateCheck]);

  useEffect(()=>{
    if (!photoNeedsSync || !photoCart || locked || invalidReview) return;
    setSale(current=>current.cart===cart && current.photoItems===photoItems ? {cart:photoCart,photoItems:nextPhotoItems} : current);
  },[cart,photoItems,nextPhotoItems,photoNeedsSync,photoCart,locked,invalidReview]);

  useEffect(()=>{
    if (!reviewOpen || !reviewing) return;
    const dialog=reviewDialog.current;
    dialog.showModal();
    boxControls.current.get(focusBox.current)?.focus();
    focusBox.current=null;
    return ()=>dialog.close();
  },[reviewOpen,reviewing]);

  useEffect(()=>{
    if(paymentStep==='warning'){
      const dialog=paymentWarning.current;
      dialog.showModal();
      return ()=>dialog.close();
    }
    if(paymentStep==='checkout')finalPayment.current?.focus();
  },[paymentStep]);

  function stop() {
    generation.current++; controller.current?.abort(); stream.current?.getTracks().forEach(t=>t.stop()); stream.current=null;
    controller.current=null;busy.current=false;starting.current=false;liveFrame.current=null;
    setCapturing(false);
    setLivePreview(null);
    if(video.current) video.current.srcObject=null;
    setRunning(false); setAutoCamera(false); setDetecting(false);
  }
  useEffect(()=>{ mounted.current=true; return ()=>{ mounted.current=false; generation.current++; controller.current?.abort(); stream.current?.getTracks().forEach(t=>t.stop()); }; },[]);
  useEffect(()=>{
    if(!cart.length)return;
    const abort=new AbortController();
    api('/quote',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({items:cart}),signal:abort.signal})
      .then(value=>{if(!abort.signal.aborted)setQuote({cart,value});})
      .catch(e=>{if(!abort.signal.aborted)setError(e.message);});
    return()=>abort.abort();
  },[cart]);

  async function detect(frame, token, engine='yolo', source='upload') {
    if(busy.current || !frame || token!==generation.current) return;
    const isLive=source==='live', isCapture=source==='capture';
    busy.current=true; setDetecting(true); const abort=new AbortController(); controller.current=abort;
    let timedOut=false;
    const isPhotoDino=engine==='dino_clip'||engine==='dino_clip_trial';
    const timeout=isPhotoDino?setTimeout(()=>{timedOut=true;abort.abort();},120_000):null;
    try {
      const blob=isCapture ? await frame : frame;
      if(!mounted.current || token!==generation.current)return;
      const form=new FormData(); form.append('file',blob,'frame.jpg');
      if(engine==='yolo')form.append('confidence',String(confidenceRef.current));
      if(isCapture)form.append('camera','true');
      if(engine==='dino_clip_trial')form.append('trial','true');
      const result=await api(isPhotoDino?'/detect/dino-clip':'/detect',{method:'POST',body:form,signal:abort.signal});
      if(!mounted.current || token!==generation.current)return;
      if(isCapture){
        if(!result.detections?.length){
          setError('빵을 찾지 못했습니다. 빵 사이를 띄우고 다시 촬영하세요. 기존 장바구니는 유지됩니다.');
          return;
        }
        const checked=applyDuplicateReview({...result,engine:'dino_clip',fromCamera:true,autoCamera,autoCart:false});
        const image=trayStore.imageURL(trayId,blob);
        clearReviewDrafts();
        setSourceImage(image);
        setPreview({...checked,analysisId:crypto.randomUUID()});
        openReview();
      }else if(isLive){
        const {image,...metadata}=result;
        liveFrame.current={blob,image,metadata:{...metadata,engine:'yolo'}};
        setLivePreview(liveFrame.current.metadata);
      }else{
        const next={...result,engine:isPhotoDino ? result.engine ?? 'dino_clip' : 'yolo',autoCart:true};
        if(engine==='dino_clip_trial' && duplicateCheck){
          const checked=applyDuplicateReview(next);
          if(!checked.duplicateReview)throw new Error('중복 검토를 적용하지 못했습니다. 사진을 다시 분석하세요.');
          setPreview({...checked,analysisId:crypto.randomUUID()});
        }else setPreview(next);
        if(reviewBlocked){
          setSourceImage(trayStore.imageURL(trayId,blob));
          clearReviewDrafts();
        }
      }
      setError('');
    } catch(e) {
      if(!mounted.current || token!==generation.current || (e.name==='AbortError' && !timedOut))return;
      const message=timedOut?'사진 분석 시간이 초과되었습니다. 잠시 후 다시 시도하세요.':e.message;
      if(isCapture){
        setError(message+' 기존 장바구니와 검토 내역을 유지했습니다.');
        return;
      }
      if(!isLive && !reviewBlocked)setPreview(null);
      setError(!isLive && reviewBlocked ? message+' 이전 사진의 검토 내역을 유지했습니다.' : message);
    }
    finally {
      if(timeout!==null)clearTimeout(timeout);
      if(controller.current===abort){
        controller.current=null;busy.current=false;
        if(mounted.current){setDetecting(false);setCapturing(false);}
      }
    }
  }
  async function start(automatic=false) {
    if(starting.current || stream.current || busy.current || locked || (automatic && captureBlocked))return;
    stop(); starting.current=true; setAutoCamera(automatic); setError(''); setNotice(''); const token=generation.current;
    try {
      if(!navigator.mediaDevices?.getUserMedia) throw new Error('카메라는 localhost 또는 HTTPS에서 지원됩니다. 사진 업로드를 사용하세요.');
      const media=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:960},height:{ideal:720}},audio:false});
      if(!mounted.current || token!==generation.current){media.getTracks().forEach(t=>t.stop());return;}
      stream.current=media; video.current.srcObject=media; await video.current.play();
      if(!mounted.current || token!==generation.current)return;
      starting.current=false;
      setReviewOpen(false);
      setRunning(true);
      media.getVideoTracks()[0].onended=()=>{ if(mounted.current && token===generation.current){stop();setError('카메라 연결이 종료되었습니다.');} };
    } catch(e){if(token===generation.current){stop();setError(e.name==='NotAllowedError'?'카메라 권한이 거부되었습니다. 사진 업로드를 사용할 수 있습니다.':e.name==='NotFoundError'?'연결된 카메라가 없습니다. 사진 업로드를 사용하세요.':e.message);}}
  }
  useEffect(()=>{
    if(!running)return; const token=generation.current;
    if(autoCamera){
      if(captureBlocked)return;
      // Never gate a 14-product capture on the 8-product YOLO preview.
      return watchCamera(video.current, ()=>{
        if(mounted.current && token===generation.current)capture();
      }, ()=>{
        if(mounted.current && token===generation.current)setError('자동 촬영을 시작하지 못했습니다. 촬영 버튼을 눌러 주세요.');
      });
    }
    const canvas=document.createElement('canvas');
    const context=canvas.getContext('2d');
    if(!context)return;
    let encoding=false;
    const timer=setInterval(()=>{
      const camera=video.current;
      if(encoding || busy.current || token!==generation.current || !camera?.videoWidth || camera.readyState<2)return;
      const scale=Math.min(1,960/camera.videoWidth);
      const width=Math.round(camera.videoWidth*scale), height=Math.round(camera.videoHeight*scale);
      if(canvas.width!==width)canvas.width=width;
      if(canvas.height!==height)canvas.height=height;
      context.drawImage(camera,0,0,width,height);
      encoding=true;
      canvas.toBlob(blob=>{
        encoding=false;
        detect(blob,token,'yolo','live');
      },'image/jpeg',.85);
    },750);
    return()=>clearInterval(timer);
  },[running,autoCamera,captureBlocked]);

  function capture() {
    if(!running || !stream.current || captureBlocked || capturing)return;
    try {
      const frame=captureFrame(video.current,captureCanvas.current);
      stop();
      setError('');setNotice('');setCapturing(true);
      detect(frame,generation.current,'dino_clip','capture');
    } catch(e) {
      setError(e.message);
    }
  }

  function confirm() {
    if(autoPhoto || confirmationBlock || confirmedAnalysis.current===activePreview)return;
    const items=confirmDetection(resolvedProducts,confirmed);
    if(!items?.length)return;
    if(running){
      if(!freezeLiveDetection(true))return;
    }else{
      setPreview({...activePreview,confirmed:true,reconcileCart:true});
    }
    confirmedAnalysis.current=activePreview;
    setQuote(null);
    setQuantityDrafts({});
    setReviewOpen(false);
    setSale({cart:items,photoItems:items});setNotice('현재 인식 결과로 장바구니를 갱신했습니다.');
  }
  async function upload(file) {
    if ((busy.current && !running) || locked) return;
    if(file.size>10*1024*1024){setError('파일은 최대 10MiB입니다.');return;}
    if(reviewBlocked && !window.confirm('미검토 후보가 있습니다. 새 사진 분석에 성공하면 기존 검토 내역을 교체할까요?'))return;
    setReviewOpen(false);
    stop();setError('');setNotice('');
    if(!cart.length)setSale(sale=>({...sale,photoItems:[]}));
    const token=generation.current;
    try {
      if(!mounted.current||token!==generation.current)return;
      if(!reviewBlocked){
        clearReviewDrafts();
        setSourceImage(trayStore.imageURL(trayId,file));setPreview(null);
      }
      await detect(file,token,photoMode);
    }catch(e){if(mounted.current&&token===generation.current)setError(e.message);}
  }
  function updatePhotoReview(update) {
    if (!reviewing || locked) return;
    if (confirmed && !reconcilesCart) {
      const baseline=recognition.items.map(({product_id,quantity})=>({product_id,quantity}));
      setSale(sale=>({...sale,photoItems:baseline}));
      setPreview(previous=>update({...previous,reconcileCart:true}));
    } else {
      setPreview(previous=>previous ? update(previous) : previous);
    }
  }
  function clearReviewDrafts() {
    setQuantityDrafts(previous => Object.fromEntries(Object.entries(previous).filter(([key]) => key.startsWith('cart-'))));
  }
  function closePhoto() {
    if (starting.current) stop();
    setReviewOpen(false);
    if (uncheckedBoxes.length && !awaitingCapture) {
      setPreview(current=>({...current,photoHidden:true}));
      return;
    }
    setPreview(null);
    setSourceImage(null);
    clearReviewDrafts();
  }
  function setQuantityDraft(key, value) {
    setQuantityDrafts(previous => {
      const next = { ...previous };
      if (value == null) delete next[key];
      else next[key] = value;
      return next;
    });
  }
  function quantityControl(key, name, quantity, disabled, update) {
    const invalid = quantityDrafts[key] != null;
    const setQuantity = value => {
      const parsed = parseQuantity(value);
      setQuantityDraft(key, parsed == null ? value : null);
      if (parsed != null && parsed !== quantity) update(parsed);
    };
    return <div className="pos-quantity">
      <button className="secondary" aria-label={name + ' 감소'} disabled={disabled || quantity <= 1}
        onClick={() => setQuantity(String(quantity - 1))}>−</button>
      <input aria-label={name} type="text" inputMode="numeric" autoComplete="off"
        aria-invalid={invalid} value={quantityDrafts[key] ?? quantity} disabled={disabled}
        onChange={event => setQuantity(event.currentTarget.value)}/>
      <button className="secondary" aria-label={name + ' 증가'} disabled={disabled || quantity >= 99}
        onClick={() => setQuantity(String(quantity + 1))}>+</button>
    </div>;
  }
  function pickerAvailability(id) {
    const inCart = cart.find(item => item.product_id === id)?.quantity ?? 0;
    if (picker.kind === 'cart-edit') {
      const moved = cart.find(item => item.product_id === picker.currentId)?.quantity ?? 0;
      return inCart + moved <= 99 ? 1 : 0;
    }
    if (picker.kind === 'cart-add') return 99 - inCart;
    if (picker.kind === 'box-edit') return 1;
    const manual = manualItems.find(item => item.product_id === id)?.quantity ?? 0;
    const reviewed = recognition.items.find(item => item.product_id === id)?.quantity ?? 0;
    return 99 - Math.max(manual, reviewed);
  }
  function selectBoxProduct(id,selection) {
    updatePhotoReview(previous => ({
      ...previous, review: { ...previous.review, [id]: selection },
      verified: { ...previous.verified, [id]: null },
      approved: { ...previous.approved, [id]: null },
    }));
  }
  function applyPicker(selection) {
    if (picker.kind === 'cart-add' && !cartLocked) {
      setCart(previous => addCartItems(previous, selection));
    } else if (picker.kind === 'cart-edit' && !cartLocked && pickerAvailability(selection) >= 1) {
      setCart(previous => replaceCartProduct(previous, picker.currentId, selection, products));
      setQuantityDraft('cart-' + picker.currentId, null);
    } else if (picker.kind === 'review-add') {
      updatePhotoReview(previous => ({
        ...previous, manualItems: addCartItems(previous.manualItems ?? [], selection),
      }));
    } else if (picker.kind === 'box-edit') {
      selectBoxProduct(picker.boxId,selection);
    }
    setPicker(null);
  }
  function freezeLiveDetection(confirmed=false) {
    const frame=liveFrame.current;
    if(!frame || frame.metadata!==activePreview || locked || awaitingCapture)return false;
    if(reviewBlocked && !window.confirm('사진에 미검토 후보가 있습니다. 기존 검토 내역을 웹캠 결과로 교체할까요?'))return false;
    const image=trayStore.imageURL(trayId,frame.blob);
    stop();
    if(!confirmed)clearReviewDrafts();
    setSourceImage(image);
    setPreview({...frame.metadata,image,confirmed,reconcileCart:confirmed});
    if(!confirmed)setReviewOpen(true);
    return true;
  }
  async function exportCurrentDetection() {
    if(!running)return exportDetectionCase(trayId,sourceImage,preview,confidence);
    if(!liveFrame.current || !livePreview)return;
    const {blob,image,metadata}=liveFrame.current;
    const url=URL.createObjectURL(blob);
    try {
      await exportDetectionCase(trayId,url,{...metadata,image},confidence);
    }finally{
      URL.revokeObjectURL(url);
    }
  }
  async function pay() {
    if(payLock.current || !canPay || !checkoutOpen)return;
    payLock.current=true;setPaying(true);onPayingChange(true);setError('');setNotice('');
    try {
      const payload=pending || {idempotency_key:crypto.randomUUID(),items:cart,expected_total:quote.total_amount};
      browserStorage.setItem(PENDING,JSON.stringify(payload));setPending(payload);
      const order=await post('/orders',payload);
      browserStorage.removeItem(PENDING);setPending(null);setQuantityDrafts({});setSale({cart:[],photoItems:[]});setPreview(null);setSourceImage(null);trayStore.save(trayId,{cart:[],confidence,preview:null,sourceImage:null},{replaceImages:true});
      setPaymentStep(null);
      setNotice(`판매 기록이 저장되었습니다 · 주문 #${order.id} · ${money(order.total_amount)}`);
    } catch(e){
      const stockError = e.code==='insufficient_stock' || e.code==='inventory_closed';
      if(stockError || e.code==='price_changed' || e.code==='product_not_found' || e.code==='product_inactive' || e.code==='invalid_request'){
        if(stockError)setPaymentStep(null);
        browserStorage.removeItem(PENDING);setPending(null);setQuote(null);
        try{setQuote({cart,value:await post('/quote',{items:cart})});}catch{/* original error remains visible */}
      }
      setError(e.message);
    } finally{payLock.current=false;setPaying(false);onPayingChange(false);}
  }
  function requestPayment() {
    if(!canPay || paymentStep || payLock.current)return;
    setPaymentStep(!pending && uncheckedBoxes.length ? 'warning' : 'checkout');
  }
  function returnToReview() {
    setPaymentStep(null);
    if(running)stop();
    openReview(uncheckedBoxes[0]?.id);
  }
  function openReview(id) {
    // A delayed permission grant must not replace a review the operator returned to.
    if (starting.current) stop();
    focusBox.current=id;
    setHighlightId(id ?? null);
    setReviewOpen(true);
  }
  function renderBoxes(onSelect) {
    const highlighted=reviewOpen && duplicateReview && reviewPreview.detections.find((d,i)=>(d.detection_id ?? i+1)===highlightId)?.box;
    return <svg viewBox={`0 0 ${activePreview.width} ${activePreview.height}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label="인식 상품 바운딩 박스">
       {boxes.map(({ detection: d, id }, i)=>{
         const [x1,y1,x2,y2]=d.box;
         const product=reviewProduct(activePreview,d,id,products);
         const low=needsYoloReview(activePreview,d,id,product);
         const needsReview=!product || low || needsStaffApproval(activePreview,d,id,product);
         const status=low ? ' · 확인 필요' : !product ? ' · 품목 선택 필요' : needsReview ? ' · 검토 필요' : '';
         const label=`${reviewPreview ? '#'+id+' ' : ''}${product?.name || '미확인 상품'}${status}`;
         const badge=photoLabels?.[i];
         const size=Math.max(14,activePreview.width/55);
         const w=Math.min(activePreview.width,(label.length+1)*size);
         const x=Math.max(0,Math.min(x1,activePreview.width-w));
         const y=Math.min(activePreview.height-size*1.6,Math.max(size*1.6,y1));
         return <g key={id} onClick={onSelect ? ()=>onSelect(id) : undefined} style={onSelect ? {pointerEvents:'all',cursor:'pointer'} : undefined}>
           <rect x={x1} y={y1} width={x2-x1} height={y2-y1}
             className={photoLabels && needsReview ? 'object-box object-box--review' : 'object-box'}/>
           {photoLabels ? badge && <>
             <title>{label}</title>
             <line className="photo-label-line" x1={badge.centerX} y1={badge.centerY} x2={badge.anchorX} y2={badge.anchorY}/>
             <rect x={badge.x} y={badge.y} width={badge.width} height={badge.height}
               rx={badge.height * .2} fill={needsReview ? 'white' : '#111318'}/>
             <text x={badge.centerX} y={badge.centerY} textAnchor="middle" dominantBaseline="central"
               fill={needsReview ? '#111318' : 'white'} fontSize={badge.height * .68} fontWeight="600">{id}</text>
             {low && <text x={badge.centerX} y={badge.centerY+badge.height} textAnchor="middle"
               className="photo-review-label" fontSize={badge.height * .50}>확인 필요</text>}
           </> : <>
             <rect x={x} y={y-size*1.6} width={w} height={size*1.6} rx={4} fill="#111318"/>
             <text x={x+size*.3} y={y-size*.4} fill="white" fontSize={size} fontWeight="600">{label}</text>
           </>}
         </g>;
       })}
       {highlighted && <rect className="object-box duplicate-highlight" x={highlighted[0]} y={highlighted[1]}
         width={highlighted[2]-highlighted[0]} height={highlighted[3]-highlighted[1]}/>}
     </svg>;
  }
  return <>
  {storageWarning&&<p role="alert" className="error">{storageWarning}</p>}
  {error && <p role="alert" className="error">{error}</p>}{notice && <p role="status" className="success">{notice}</p>}
  <div className="pos-grid"><section className="card recognition" inert={checkoutOpen ? true : undefined}><div className="card-head"><h2>상품 인식</h2><span className="badge" role="status">
      {capturing ? '촬영 사진 정밀 분석 중…' : autoCamera ? (running ? '자동 촬영 대기' : '카메라 연결 중…')
        : detecting ? (running ? '상품 인식 중' : '사진 분석 중…')
        : activePreview && !activePreview.photoHidden ? `인식 후보 ${boxes.length}개`
        : running ? '카메라 작동 중' : '카메라 대기'}
    </span></div>
    <div className={photo || capturing ? 'camera-stage photo-stage' : 'camera-stage'}>
      <video ref={video} muted playsInline aria-label="웹캠 영상" className={running?'':'inactive'}/>
      <canvas ref={captureCanvas} className="detection-image" aria-label="정밀 분석 중인 촬영 사진" style={{display:capturing?'block':'none'}}/>
      {!running && !capturing && ((!preview && !sourceImage) || preview?.photoHidden) &&
        <p className="empty camera-placeholder">빵 사이를 띄워 놓고 자동 촬영을 시작하세요.</p>}
      {!capturing && photo && <img className="detection-image" src={photo} alt="빵 분석 이미지"/>}
      {!capturing && activePreview && !(!running && preview?.photoHidden) && renderBoxes(reviewing && !locked && !photoAnalyzing ? openReview : undefined)}
    </div>
    {!capturing && activePreview?.warnings.map(w=><p className="error" key={w}>{w}</p>)}
    <div className="actions">
      {running ? <button onClick={capture} disabled={captureBlocked}>{autoCamera ? '지금 촬영' : '촬영 후 정밀 인식'}</button>
        : <>
          <button onClick={()=>start(true)} disabled={autoCamera || photoAnalyzing || captureBlocked || awaitingCapture}>
            {preciseCount ? `${preciseCount}종 자동 촬영` : '자동 촬영'}
          </button>
          <button className="secondary" onClick={()=>start()} disabled={autoCamera || photoAnalyzing || locked || awaitingCapture}>
            카메라 시작{yoloCount ? ` (${yoloCount}종 미리보기)` : ''}
          </button>
        </>}
      <button className="secondary" onClick={stop} disabled={(photoAnalyzing && !capturing) || locked}>{capturing?'분석 취소':'중지'}</button>
    </div>
    {autoCamera && running && <p className="muted recognition-note" role="status">
      빵 전체를 화면에 담고 잠시 멈춰 주세요. 약 1.2초간 화면이 안정되면 한 장을 촬영해 정밀 인식합니다.
    </p>}
    {!running && !awaitingCapture && uncheckedBoxes.length>0 && <p className="muted recognition-note">이전 인식 결과를 검수하면 자동 촬영할 수 있습니다.</p>}
    <div className="actions camera-test-upload" inert={autoCamera ? true : undefined}>
      <label>사진 분석 방식 <select aria-label="사진 분석 방식" value={photoMode} onChange={e=>setPhotoMode(e.target.value)} disabled={photoAnalyzing || locked}><option value="yolo">빠른 인식{yoloCount ? ` (${yoloCount}종)` : ''}</option><option value="dino_clip">정밀 인식{preciseCount ? ` (후보 ${preciseCount}종)` : ''}</option><option value="dino_clip_trial">정밀 인식 (시험 모드)</option></select></label>
      <label className="upload">사진 업로드<input type="file" accept="image/jpeg,image/png" disabled={photoAnalyzing || locked || awaitingCapture} onChange={e=>{const f=e.target.files?.[0];if(f)upload(f);e.target.value='';}}/></label>
    </div>
    {running && <CameraHint layout={layout} live/>}
    {running && (!autoCamera || awaitingCapture) && <p className="muted recognition-note">{awaitingCapture
      ? '새 촬영에 성공하면 이전 검수 내역이 교체됩니다. 이전 결과로 돌아가려면 중지를 누르세요.'
      : uncheckedBoxes.length
      ? '촬영하려면 카메라를 중지하고 이전 인식 결과를 먼저 검수하세요.'
      : '빵 전체가 보이게 한 장을 촬영하세요. 실시간 박스가 없어도 정밀 인식할 수 있습니다.'}</p>}
    {awaitingCapture && !running && !capturing && <p className="muted recognition-note">촬영 결과를 검수하고 상품을 확정하거나 결과를 취소하세요.</p>}
    {photoMode==='dino_clip_trial' && <div className="duplicate-option">
      <label><input type="checkbox" checked={duplicateCheck} disabled={photoAnalyzing || locked}
        onChange={e=>setDuplicateCheck(e.target.checked)}/>중복 검토</label>
      <span>다음 사진부터 90% 이상 겹친 작은 박스는 제외하고, 여러 개면 함께 검토합니다.</span>
    </div>}
    <div className="confidence-controls"><details><summary>인식 설정</summary><label className="range">인식 민감도 기준<input type="range" min=".05" max=".8" step=".05" value={confidence} onChange={e=>setConfidence(Number(e.target.value))}/></label>{activePreview&&!dinoPreview&&<button className="text" onClick={()=>exportCurrentDetection().catch(e=>setError(e.message))}>인식 기록 내보내기</button>}</details></div>
    <p className="muted recognition-note" role="status" data-image-save={saving?'saving':storageWarning?'failed':'saved'} hidden={!saving&&!storageWarning}>{saving?'트레이 저장 중…':'저장 상태를 확인하세요.'}</p>
    <div className="pos-detection-actions" inert={capturing ? true : undefined}>
      {cameraReview ? <span className="duplicate-summary" role="status">
        겹친 박스 {duplicateReview.groups.length}묶음 · 품목 확인 후보 {conflicts}개
        {countChecks>0 && ` · 수량 확인 ${countChecks}개`}
      </span> : duplicateReview && <span className="duplicate-summary" role="status">
        중복 검토 적용 · {duplicateReview.groups.length}묶음 · 자동 제외 {excludedSingles}개
      </span>}
      {running && !awaitingCapture && activePreview && <>
        <button className="secondary" disabled={locked || !boxes.length} onClick={()=>freezeLiveDetection()}>현재 인식 결과 수정</button>
        <button disabled={!!confirmationBlock} onClick={confirm}>상품 확정</button>
      </>}
      {reviewing && <button className="secondary" disabled={locked || photoAnalyzing} onClick={()=>openReview()}>인식 결과 검수</button>}
      {((reviewPreview && !reviewPreview.photoHidden) || photoFailed) && <button className="text" disabled={locked || photoAnalyzing}
        onClick={()=>{closePhoto();if(photoFailed)setError('');}}>{awaitingCapture ? '촬영 결과 취소' : photoFailed ? '분석하지 못한 사진 닫기' : '사진 분석 결과 닫기'}</button>}
    </div>
    {running && !awaitingCapture && activePreview && confirmationBlock && <p className="muted recognition-note">{confirmationBlock}</p>}
  </section>
  <section className="card cart">
    <div className="card-head"><h2>{checkoutOpen ? '결제' : '장바구니'}</h2><span className="badge">{cart.length}종 · {totalQuantity}개</span></div>
    {!checkoutOpen && reviewBlocked && !pending && <button className="duplicate-prompt" disabled={photoAnalyzing} onClick={returnToReview}>
      미검토 {uncheckedBoxes.length}개 · 결제 전 검수하기
    </button>}
    {!checkoutOpen && !reviewBlocked && (!photoCart || invalidReview || uncheckedBoxes.some(box=>!box.low)) && <p className="pos-cart-alert muted" role="status">
      {!photoCart ? '상품별 수량을 99개 이하로 조정하세요.' : invalidReview ? '검수 수량을 확인해 주세요.' : '검수할 인식 결과가 있습니다.'}
    </p>}
    <div className="cart-content">
    <div className="cart-items">{!cart.length && <p className="empty">아직 담긴 상품이 없습니다.</p>}
  {cart.map(item=>{
    const p=products.find(product=>product.id===item.product_id);
    const name=p?.name ?? `상품 ${item.product_id}`;
    return <div className="pos-cart-row" key={item.product_id}>
      <ProductImage product={p} className="pos-cart-photo"/>
      <div className="pos-cart-product">
        {checkoutOpen ? <strong>{name}</strong> : <button className="text" aria-label={`${name} 상품 변경`} disabled={cartLocked || !products.length}
          onClick={() => setPicker({kind:'cart-edit',currentId:item.product_id})}>{name}</button>}
        {!checkoutOpen && uncheckedBoxes.some(box=>box.low && box.product?.id===item.product_id) &&
          <span className="pos-review-badge">확인 필요</span>}
        <small className="muted">{p ? money(p.price) + ' / 개' : '단가 확인 중'}</small>
        {checkoutOpen ? <span>{item.quantity}개</span> : quantityControl('cart-' + item.product_id, `${name} 수량`, item.quantity, cartLocked,
          value => setCart(previous => changeQuantity(previous,item.product_id,value)))}
      </div>
      <div className="pos-cart-subtotal">
        {!checkoutOpen && <button className="text pos-cart-remove" aria-label={`${name} 삭제`} disabled={cartLocked} onClick={() => {
          setQuantityDraft('cart-' + item.product_id, null);
          setCart(previous => previous.filter(row => row.product_id !== item.product_id));
        }}><SidebarIcon name="x"/></button>}
        {p && <strong>{money(p.price * item.quantity)}</strong>}
      </div>
    </div>;
  })}
  </div></div>
  {!checkoutOpen && <button className="secondary pos-cart-add" disabled={cartLocked || !products.length}
    onClick={() => setPicker({kind:'cart-add'})}>+ 상품 추가</button>}
  <div className="checkout"><div className="total"><span>총 결제금액</span>
    <strong>{pending && pending.items.length !== cart.length ? '거래 결과 확인 필요'
      : pending || quote || cartPricesReady ? money(pending?.expected_total ?? quote?.total_amount ?? previewAmount) : '단가 확인 중'}</strong></div>
  {pending&&<p className="error">결제 결과 확인이 필요합니다. 장바구니를 유지한 채 동일 거래를 재시도하세요. 중복 저장되지 않습니다.</p>}
  {invalidCart && <p className="error" role="status">수량을 1~99 사이의 정수로 입력하세요.</p>}
  {checkoutOpen ? <>
    <button className="pay" ref={finalPayment} disabled={!canPay} onClick={pay}>{paying?'저장 중…':pending?'동일 거래 재시도':'최종 결제'}</button>
    <button className="text" disabled={paying} onClick={()=>setPaymentStep(null)}>장바구니로 돌아가기</button>
  </> : <>
    <button className="pay" disabled={!canPay} onClick={requestPayment}>{pending?'동일 거래 재시도':'결제하기'}</button>
    <button className="text" disabled={cartLocked || !cart.length} onClick={() => { setQuantityDrafts({}); setCart([]); }}>장바구니 비우기</button>
  </>}
  </div></section></div>
  {paymentStep==='warning' && <dialog className="pos-payment-warning" ref={paymentWarning}
    aria-labelledby="payment-warning-title" aria-describedby="payment-warning-message"
    onCancel={event=>{event.preventDefault();setPaymentStep(null);}}
    onClick={event=>{if(event.target===event.currentTarget)setPaymentStep(null);}}>
    <div className="pos-payment-warning-body">
      <svg width="48" height="48" viewBox="0 0 48 48" aria-hidden="true">
        <path d="M20.8 8.7a3.7 3.7 0 0 1 6.4 0l17 28.8a3.5 3.5 0 0 1-3 5.3H6.8a3.5 3.5 0 0 1-3-5.3Z" fill="#e5751b"/>
        <path d="M24 19v10" stroke="white" strokeWidth="3.4" strokeLinecap="round"/>
        <circle cx="24" cy="35" r="1.8" fill="white"/>
      </svg>
      <h2 id="payment-warning-title">미확인 상품 {uncheckedBoxes.length}개</h2>
      <p id="payment-warning-message">그대로 결제하시겠습니까?</p>
      <div className="pos-payment-warning-actions">
        <button className="pos-payment-review" onClick={returnToReview}>다시 확인</button>
        <button className="pos-payment-proceed" disabled={!canPay} onClick={()=>setPaymentStep('checkout')}>결제하기</button>
      </div>
    </div>
  </dialog>}
  {reviewOpen && reviewing && <dialog className="pos-review-dialog product-picker" ref={reviewDialog}
    aria-labelledby="pos-review-title"
    onCancel={event=>{event.preventDefault();setReviewOpen(false);}}
    onClick={event=>{if(event.target===event.currentTarget)setReviewOpen(false);}}>
    <div className="pos-review">
      <header className="product-picker-head">
        <h2 id="pos-review-title">인식 결과 검수</h2>
        <button className="text" onClick={()=>setReviewOpen(false)}>닫기</button>
      </header>
      <div className="pos-review-body">
      {reviewPhoto && <div className="camera-stage photo-stage review-photo">
        <img className="detection-image" src={reviewPhoto} alt="검수할 빵 사진"/>
        {renderBoxes(id=>boxControls.current.get(id)?.focus())}
      </div>}
      <div className="pos-review-list">
    {awaitingCapture && <p className="muted recognition-note">정밀 촬영 · {boxes.length}개 후보의 품목과 수량을 확인하세요.
      {cart.length>0 && ' 상품을 확정하면 기존 장바구니를 교체합니다.'}</p>}
    {awaitingCapture && <div className="camera-retake">
      <CameraHint layout={layout}/>
      <button className="secondary" disabled={locked || photoAnalyzing} onClick={()=>{
        setReviewOpen(false);
        start(reviewPreview.autoCamera===true);
      }}>다시 촬영</button>
    </div>}
    {duplicateReview ? <div className="duplicate-guide">
      {cameraReview ? <strong role="status">정밀 촬영 · 미검토 {uncheckedBoxes.length}개</strong>
        : <strong role="status">중복 검토 · 미검토 {uncheckedBoxes.length}개 · 자동 제외 {excludedSingles}개</strong>}
      {conflicts>0 && <p>품목 확인 표시가 있는 빵은 사진과 상품명을 비교한 뒤 승인하세요. 틀리면 품목을 수정하세요.</p>}
      {countChecks>0 && <p>수량 확인 표시가 있는 박스는 사진 속 빵 개수와 비교하고 필요하면 수량을 수정한 뒤 승인하세요.</p>}
      {duplicateReview.groups.length>0 && <p>묶음별로 사진을 보고 실제 빵에 해당하는 박스만 승인하세요. 여러 빵을 감싼 박스는 제외하세요.</p>}
      {excludedSingles>0 && <p>자동 제외된 박스가 다른 빵이라면 복원한 뒤 승인하세요.</p>}
    </div> : reviewPreview.trial&&<p className="muted recognition-note">시험 모드 · DINO 검토 필요 {pendingReviewCount}개</p>}
    {reviewPreview.detections.length > 0 && <ul className={`detections detection-review${reviewPreview.trial || cameraReview ? ' detection-review--trial' : ''}`}>{reviewRows(reviewPreview).map(({d,id,group})=>{
      const product=reviewProduct(reviewPreview,d,id,products);
      const pendingApproval=needsStaffApproval(reviewPreview,d,id,product);
      const low=needsYoloReview(reviewPreview,d,id,product);
      const quantity=reviewPreview.quantities?.[id] ?? 1;
      const excluded = reviewPreview.excluded?.[id];
      const single=d.duplicate?.role==='single';
      const alternative=pendingApproval && (d.classReview==='advisor' ? d.camera_alternative
        : d.countReview && !product && d.needs_review ? d
        : d.classReview==='competing' && reviewPreview.detections.find(other=>other.predicted_class===d.second_class && !other.needs_review));
      const suggestion=alternative && products.find(p=>p.id===alternative.product_id && p.class_id===alternative.class_id);
      const groupLabel=group ? `묶음 ${group} · ${d.duplicate.role==='parent'?'전체 영역':'개별 후보'}` : null;
      const highlight=duplicateReview ? {onMouseEnter:()=>setHighlightId(id),onFocus:()=>setHighlightId(id),
        onPointerDown:()=>setHighlightId(id),className:highlightId===id?'review-highlight':undefined} : {};
      if (excluded) return <li key={id} {...highlight}>
        <span>#{id} · {single ? `${product?.name ?? d.name} · #${d.duplicate.parentId} 안쪽 자동 제외` : '제외됨'}</span>
        <button className="text" aria-label={`박스 ${id} 복원`} disabled={!reviewing || locked} onClick={() => updatePhotoReview(previous => ({
          ...previous, excluded: { ...previous.excluded, [id]: false },
        }))}>복원</button>
      </li>;
      return <li key={id} {...highlight}>
        <div><strong>#{id} · {product?.name || '미확인 상품'}</strong>
          {groupLabel && <span className="pos-review-badge">{groupLabel}</span>}
          {d.countReview && pendingApproval && <span className="pos-review-badge">수량 확인 · 겹친 박스 보정</span>}
          {d.classReview && pendingApproval && <span className="pos-review-badge">
            {d.classReview==='advisor' ? (d.camera_alternative?.source==='context' ? '품목 확인 · 주변에서 찾은 후보' : '품목 확인 · 보조 모델과 다름') :
              d.classReview==='view' ? '품목 확인 · 촬영 범위에 따라 결과가 다름' :
              d.classReview==='competing' ? '품목 확인 · 다른 후보 있음' : '품목 확인 · 한 개만 인식'}
          </span>}
          {suggestion && suggestion.id!==product?.id && <button className="text review-alternative"
            aria-label={`박스 ${id} ${suggestion.name} 선택`} disabled={locked}
            onClick={()=>selectBoxProduct(id,suggestion.id)}>{suggestion.name} 선택</button>}
          {single && <span className="pos-review-badge">#{d.duplicate.parentId} 안쪽 복원</span>}
          {low && <span className="pos-review-badge">확인 필요</span>}
          <p className="muted">{pendingApproval ? '검토 필요 · 수량 및 금액 보류'
            : product ? `단가 ${money(product.price)} · 소계 ${money(product.price * quantity)}` : '품목을 선택해 주세요.'}</p>
        </div>
        <button className="text review-product" aria-label={'박스 '+id+' 품목 수정'}
          ref={node=>{if(node)boxControls.current.set(id,node);else boxControls.current.delete(id);}}
          disabled={locked || !products.length} onClick={() => setPicker({kind:'box-edit',boxId:id,currentId:product?.id})}>
          {product ? '품목 수정' : '품목 선택'}
        </button>
        {quantityControl('box-' + id, `박스 ${id} 수량`, quantity, locked, value =>
          updatePhotoReview(previous => ({
            ...previous, quantities: { ...previous.quantities, [id]: value },
            verified: { ...previous.verified, [id]: null },
            ...(previous.duplicateReview ? {approved:{...previous.approved,[id]:null}} : {}),
          })))}
        {low && <button className="secondary" aria-label={`박스 ${id} 품목·수량 확인`}
          disabled={locked || quantityDrafts['box-' + id] != null} onClick={()=>updatePhotoReview(previous=>({
            ...previous, verified:{...previous.verified,[id]:product.id},
          }))}>품목·수량 확인</button>}
        {reviewing && pendingApproval && <button className="secondary" aria-label={`박스 ${id} 승인`}
          disabled={locked || !product || quantityDrafts['box-' + id] != null} onClick={() => {
            if(duplicateReview)boxControls.current.get(id)?.focus({preventScroll:true});
            updatePhotoReview(previous => ({
              ...previous, approved: { ...previous.approved, [id]: product.id },
            }));
          }}>승인</button>}
        {reviewing && <button className="text" aria-label={`박스 ${id} 제외`} disabled={locked}
          onClick={() => {
            setQuantityDraft('box-' + id, null);
            updatePhotoReview(previous => ({
              ...previous, excluded: { ...previous.excluded, [id]: true },
              verified: { ...previous.verified, [id]: null },
              approved: { ...previous.approved, [id]: null },
            }));
          }}>제외</button>}
      </li>;
    })}</ul>}
    {reviewing && <div className="actions manual-add review-add">
      <button className="secondary" onClick={() => setPicker({kind:'review-add'})}
        disabled={locked || !products.length}>누락 상품 추가</button>
    </div>}
    {manualItems.length > 0 && <ul className="detections detection-review review-manual">
      {manualItems.map(item => {
        const product = products.find(p => p.id === item.product_id);
        return <li key={item.product_id}>
          <span>{product?.name ?? item.product_id} · 수동 추가
            {product && <small className="muted">단가 {money(product.price)} · 소계 {money(product.price * item.quantity)}</small>}
          </span>
          {quantityControl('manual-' + item.product_id, `${product?.name ?? item.product_id} 수동 추가 수량`, item.quantity, locked,
            quantity => updatePhotoReview(previous => ({
              ...previous, manualItems: changeQuantity(previous.manualItems, item.product_id, quantity),
            })))}
          <button className="text" disabled={locked} onClick={() => {
            setQuantityDraft('manual-' + item.product_id, null);
            updatePhotoReview(previous => ({
              ...previous, manualItems: previous.manualItems.filter(row => row.product_id !== item.product_id),
            }));
          }}>삭제</button>
        </li>;
      })}
    </ul>}
      </div></div>
    <div className="actions review-actions">
      <strong>검수 소계 {money(recognition.total)}</strong>
      {!autoPhoto && !confirmed && <button disabled={!!confirmationBlock} onClick={confirm}>상품 확정</button>}
      <button className={autoPhoto || confirmed ? undefined : "secondary"} onClick={()=>setReviewOpen(false)}>검수 닫기</button>
    </div>
    {!autoPhoto && !confirmed && confirmationBlock && <p className="muted recognition-note" role="status">{confirmationBlock}</p>}
    </div>
  </dialog>}
  {picker && <ProductPicker title={picker.kind.endsWith('-edit') ? '품목 수정' : '상품 추가'}
    products={products} single={picker.kind.endsWith('-edit')} currentId={picker.currentId}
    available={pickerAvailability} onDismiss={() => setPicker(null)} onApply={applyPicker}/>}
  </>;
}
