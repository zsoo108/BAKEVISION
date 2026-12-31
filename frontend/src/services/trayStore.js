import {createImageRepository} from './trayImages.js';
export const WORKSPACE_KEY = 'bakevision.workspace.v2';
export const trayKey = (id, suffix) => `bakevision.tray.${id}.${suffix}`;
const validId = id => typeof id === 'string' && /^[a-zA-Z0-9-]{16,80}$/.test(id);
export function readJSON(storage, key, fallback) {
  try { return JSON.parse(storage.getItem(key)) ?? fallback; } catch { return fallback; }
}
export function loadWorkspace(storage, legacyId, newId = () => crypto.randomUUID()) {
  const saved = readJSON(storage, WORKSPACE_KEY, null);
  if (saved?.version === 2 && Array.isArray(saved.trays)) {
    const trays = saved.trays.filter((t,i,a) => validId(t.id) && [1,2].includes(t.number) && a.findIndex(x=>x.id===t.id || x.number===t.number)===i).slice(0,2);
    if (trays.length) return {version:2,trays,activeId:trays.some(t=>t.id===saved.activeId)?saved.activeId:trays[0].id};
  }
  const id = validId(legacyId) ? legacyId : newId();
  return {version:2,trays:[{id,number:1}],activeId:id};
}
export function addTray(workspace, id) {
  if (workspace.trays.length >= 2) return workspace;
  const number = workspace.trays.some(t=>t.number===1) ? 2 : 1;
  return {...workspace,trays:[...workspace.trays,{id,number}],activeId:id};
}
export function removeTray(workspace, id) {
  if (workspace.trays.length <= 1) return workspace;
  const trays=workspace.trays.filter(t=>t.id!==id);
  return {...workspace,trays,activeId:workspace.activeId===id?trays[0].id:workspace.activeId};
}
export function createTrayStore(storage,images=createImageRepository()) {
  const memory=new Map(),queues=new Map(),versions=new Map(),restoring=new Map(),urls=new Map(),blobCache=new Map(),unresolved=new Set();
  let clock=0;
  const hasImages=draft=>!!(draft?.sourceImage||draft?.preview?.image);
  const compact=draft=>{
    const {sourceImage,preview,...other}=draft;
    const {image,...details}=preview||{};
    return {...other,preview:preview?details:null,storageVersion:3,hasImages:hasImages(draft)};
  };
  function enqueue(id,task){
    const next=(queues.get(id)||Promise.resolve()).catch(()=>{}).then(task);
    queues.set(id,next);return next;
  }
  function imageURL(id,blob){
    for(const [url,existing] of urls.get(id)||[])if(existing===blob)return url;
    const url=URL.createObjectURL(blob);
    if(!urls.has(id))urls.set(id,new Map());urls.get(id).set(url,blob);return url;
  }
  function releaseUnused(id,draft={}){
    for(const [url] of urls.get(id)||[]){
      if(url!==draft.sourceImage&&url!==draft.preview?.image){URL.revokeObjectURL(url);urls.get(id).delete(url);}
    }
  }
  async function toBlob(id,value){
    if(!value)return null;
    if(value instanceof Blob)return value;
    if(urls.get(id)?.has(value))return urls.get(id).get(value);
    if(typeof value!=='string'||!value.startsWith('data:image/'))throw new Error('Invalid stored image');
    const response=await fetch(value);return response.blob();
  }
  function metadataWrite(id,value){try{storage.setItem(trayKey(id,'draft'),JSON.stringify(value));return true;}catch{return false;}}
  const store={
    imageURL,
    // Inspecting another tab before closing it must not mark its images as restored.
    read(id) { return memory.get(id) ?? readJSON(storage,trayKey(id,'draft'),{}); },
    pending(id) { return readJSON(storage,trayKey(id,'pending'),null); },
    restore(id) {
      if(restoring.has(id))return restoring.get(id);
      const task=(async()=>{
        await (queues.get(id)||Promise.resolve()).catch(()=>{});
        if(memory.has(id))return {draft:memory.get(id),warning:''};
        const saved=readJSON(storage,trayKey(id,'draft'),{});
        if(saved.storageVersion!==3&&hasImages(saved)){
          memory.set(id,saved);
          const warning=await store.save(id,saved);
          return {draft:saved,warning};
        }
        let record;
        try{record=await images.get(id);}catch{
          if(saved.hasImages)unresolved.add(id);
          const draft={...saved,sourceImage:null,preview:saved.preview?.duplicateReview ? saved.preview : null};memory.set(id,draft);
          return {draft,warning:saved.hasImages?'이미지 보관함을 열 수 없습니다. 장바구니는 유지되며 이미지는 다시 업로드할 수 있습니다.':''};
        }
        const metadata=(record?.metadata?.savedAt||0)>(saved.savedAt||0)?record.metadata:saved;
        clock=Math.max(clock,Number(metadata.savedAt)||0);
        const draft={...metadata,sourceImage:null,preview:null};
        let warning='';
        if(metadata.hasImages && metadata.preview?.duplicateReview){
          // A delayed image write must never reinstate older approvals or a different tray photo.
          draft.preview=metadata.preview;
          if(metadata.preview.analysisId && record?.preview?.analysisId===metadata.preview.analysisId && record.preview.image){
            if(record.source)draft.sourceImage=imageURL(id,record.source);
            draft.preview={...metadata.preview,image:imageURL(id,record.preview.image)};
          }else{
            unresolved.add(id);
            warning='최근 사진을 복원하지 못했습니다. 중복 검토 내역은 유지했습니다. 필요하면 사진을 다시 업로드하세요.';
          }
        }else if(metadata.hasImages){
          if(record?.source)draft.sourceImage=imageURL(id,record.source);
          if(record?.preview?.image)draft.preview={...record.preview,image:imageURL(id,record.preview.image)};
          if(!draft.sourceImage&&!draft.preview){unresolved.add(id);warning='저장된 이미지를 찾을 수 없습니다. 장바구니는 유지됩니다. 이미지를 다시 업로드하세요.';}
          else if(metadata.imagePending&&metadata.savedAt!==record?.metadata?.savedAt)warning='최근 이미지 저장이 완료되지 않아 마지막 저장 이미지를 복원했습니다. 장바구니는 유지됩니다.';
        }
        memory.set(id,draft);return {draft,warning};
      })();
      restoring.set(id,task);task.then(()=>restoring.delete(id),()=>restoring.delete(id));return task;
    },
    save(id,draft,{replaceImages=false}={}) {
      // An explicitly discarded review must not reappear after a failed image read.
      const discardedReview=memory.get(id)?.preview?.duplicateReview && draft.preview===null;
      memory.set(id,draft);
      if(replaceImages || discardedReview)unresolved.delete(id);
      const version=(versions.get(id)||0)+1;versions.set(id,version);
      const old=readJSON(storage,trayKey(id,'draft'),{});
      if(unresolved.has(id)&&!hasImages(draft)){
        metadataWrite(id,{...compact(draft),hasImages:true,preview:draft.preview?.duplicateReview ? draft.preview : old.preview||null,imagePending:!!old.imagePending,savedAt:clock=Math.max(Date.now(),clock+1)});
        return Promise.resolve('이미지를 복원하지 못했습니다. 장바구니는 저장하며 기존 이미지 보관함은 변경하지 않습니다.');
      }
      const migrating=old.storageVersion!==3&&hasImages(old);
      const metadata={...compact(draft),savedAt:clock=Math.max(Date.now(),clock+1),imagePending:hasImages(draft)};
      // Never overwrite the only legacy copy until the Blob transaction commits.
      let metadataSaved=migrating?false:metadataWrite(id,metadata);
      return enqueue(id,async()=>{
        if(versions.get(id)!==version)return '';
        try{
          const previous=blobCache.get(id);
          const source=previous&&previous.sourceURL===draft.sourceImage?previous.source:await toBlob(id,draft.sourceImage);
          const rendered=previous&&previous.previewURL===draft.preview?.image?previous.rendered:
            draft.preview?.image===draft.sourceImage?source:await toBlob(id,draft.preview?.image);
          const done={...metadata,imagePending:false};
          await images.put(id,{metadata:done,source,preview:draft.preview?{...draft.preview,image:rendered}:null});
          unresolved.delete(id);
          blobCache.set(id,{sourceURL:draft.sourceImage,source,previewURL:draft.preview?.image,rendered});
          if(versions.get(id)===version)metadataSaved=metadataWrite(id,done);
          if(memory.has(id))releaseUnused(id,memory.get(id));
          return metadataSaved?'':'브라우저의 작은 상태 저장에 실패했습니다. 이미지 보관함에는 저장했지만 새로고침 전 저장 공간을 확인하세요.';
        }catch{
          return migrating?'기존 이미지의 보관함 이전에 실패했습니다. 기존 저장 데이터는 보존했습니다.':
            metadataSaved?'이미지 보관함 저장에 실패했습니다. 현재 트레이와 장바구니는 유지되지만 새로고침 후 최근 이미지는 복원되지 않을 수 있습니다.':
            '브라우저 저장을 사용할 수 없습니다. 현재 트레이는 유지되지만 새로고침 시 복원되지 않을 수 있습니다.';
        }
      });
    },
    clear(id) {
      const version=(versions.get(id)||0)+1;versions.set(id,version);blobCache.delete(id);
      let original;try{original=storage.getItem(trayKey(id,'draft'));}catch{}
      const tombstone={storageVersion:3,savedAt:clock=Math.max(Date.now(),clock+1),cart:[],hasImages:false,preview:null};
      metadataWrite(id,tombstone);
      return enqueue(id,async()=>{try{
        await images.delete(id);
        if(versions.get(id)===version){memory.delete(id);unresolved.delete(id);releaseUnused(id);}
        if(versions.get(id)===version)try{storage.removeItem(trayKey(id,'draft'));}catch{}
        return '';
      }catch{
        if(versions.get(id)===version)try{if(original)storage.setItem(trayKey(id,'draft'),original);else storage.removeItem(trayKey(id,'draft'));}catch{}
        return '이미지 보관함 정리에 실패했습니다. 기존 트레이는 유지합니다. 다시 초기화해 주세요.';
      }});
    },
  };
  return store;
}
let storage;
try { storage=globalThis.sessionStorage;storage?.getItem(WORKSPACE_KEY); } catch { storage=null; }
if (!storage) { storage={getItem:()=>null,setItem:()=>{throw new Error('sessionStorage unavailable');},removeItem:()=>{}}; }
export const browserStorage=storage;
export const trayStore=createTrayStore(storage);
export function initialWorkspace() {
  const url=new URL(location.href);
  const legacyId=url.searchParams.get('tray') || storage.getItem('bakevision.tray.session');
  const workspace=loadWorkspace(storage,legacyId);
  const first=workspace.trays[0].id;
  const legacy=readJSON(storage,'bakery.pending-order.v1',null);
  if (legacy && !trayStore.pending(first)) {
    try { storage.setItem(trayKey(first,'pending'),JSON.stringify(legacy));storage.removeItem('bakery.pending-order.v1'); } catch { /* retain the old pending request */ }
  }
  if (url.searchParams.has('tray')) {url.searchParams.delete('tray');history.replaceState(history.state,'',url);}
  return workspace;
}
