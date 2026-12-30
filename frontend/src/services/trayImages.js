// IndexedDB values are structured-cloned Blobs, never JSON/base64 strings.
export const IMAGE_DB = 'bakevision-tray-images-v1';
export const IMAGE_STORE = 'trays';
export function createImageRepository(indexedDB = globalThis.indexedDB) {
  let opening;
  function open() {
    if (!indexedDB) return Promise.reject(new Error('IndexedDB unavailable'));
    if (!opening) opening = new Promise((resolve,reject)=>{
      let settled=false;
      const request=indexedDB.open(IMAGE_DB,1);
      const fail=()=>{if(!settled){settled=true;clearTimeout(timer);reject(new Error('Image database unavailable'));}};
      const timer=setTimeout(fail,5000);
      request.onupgradeneeded=()=>{if(!request.result.objectStoreNames.contains(IMAGE_STORE))request.result.createObjectStore(IMAGE_STORE);};
      request.onerror=fail;request.onblocked=fail;
      request.onsuccess=()=>{
        if(settled){request.result.close();return;}
        settled=true;clearTimeout(timer);const db=request.result;
        db.onversionchange=()=>{db.close();opening=null;};resolve(db);
      };
    }).catch(error=>{opening=null;throw error;});
    return opening;
  }
  async function transaction(id,mode,value,remove=false) {
    const db=await open();
    return new Promise((resolve,reject)=>{
      const tx=db.transaction(IMAGE_STORE,mode),store=tx.objectStore(IMAGE_STORE);
      const req=remove?store.delete(id):mode==='readonly'?store.get(id):store.put(value,id);
      // A request's success is not sufficient: publish only on transaction commit.
      tx.oncomplete=()=>resolve(req.result);
      tx.onerror=tx.onabort=()=>reject(new Error('Image transaction failed'));
    });
  }
  return {get:id=>transaction(id,'readonly'),put:(id,value)=>transaction(id,'readwrite',value),delete:id=>transaction(id,'readwrite',null,true)};
}
