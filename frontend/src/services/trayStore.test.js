import test from 'node:test';
import assert from 'node:assert/strict';
import {loadWorkspace,addTray,removeTray,createTrayStore,WORKSPACE_KEY,trayKey} from './trayStore.js';
const first='tray-first-00000001',second='tray-second-0000002';
function storage(){const values=new Map();return {getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)};}
test('existing session migrates without changing its ID; reload restores both tabs and active tab',()=>{
  const s=storage(),one=loadWorkspace(s,first,()=>{throw Error('must preserve existing ID');});
  assert.equal(one.trays[0].id,first);
  const two=addTray(one,second);s.setItem(WORKSPACE_KEY,JSON.stringify(two));
  assert.deepEqual(loadWorkspace(s,null),two);
  assert.equal(addTray(two,'third-not-allowed'),two);
});
test('closing either tab preserves its neighbour and never removes the final tab',()=>{
  const s=storage(),two=addTray(loadWorkspace(s,first),second);
  assert.deepEqual(removeTray(two,first).trays,[{id:second,number:2}]);
  const remaining=removeTray(two,second);assert.equal(remaining.activeId,first);
  assert.equal(removeTray(remaining,first),remaining);
  assert.equal(addTray(remaining,second).trays[1].number,2);
});
function images(){const records=new Map();return {get:async id=>records.get(id),put:async(id,value)=>records.set(id,value),delete:async id=>records.delete(id)};}
const image='data:image/png;base64,Zmlyc3Q=';

test('Blob images, carts, confidence and pending payment survive reload independently',async()=>{
 const s=storage(),db=images(),store=createTrayStore(s,db);
 const a={cart:[{product_id:2,quantity:2}],preview:{image,items:[],width:80,height:40},sourceImage:image,confidence:.1};
 const b={cart:[{product_id:6,quantity:3}],preview:{image,items:[]},sourceImage:image,confidence:.55};
 await store.save(first,a);await store.save(second,b);
 s.setItem(trayKey(first,'pending'),JSON.stringify({idempotency_key:'original-payment-key',items:a.cart}));
 assert(!s.getItem(trayKey(first,'draft')).includes('data:image'));
 const reload=createTrayStore(s,db);await reload.restore(first);await reload.restore(second);
 assert.deepEqual(reload.read(first).cart,a.cart);assert.deepEqual(reload.read(second).cart,b.cart);
 assert.match(reload.read(first).sourceImage,/^blob:/);assert.equal(reload.read(first).preview.width,80);
 assert.equal(reload.pending(second),null);assert.equal(reload.pending(first).idempotency_key,'original-payment-key');
 await reload.clear(second);assert.deepEqual(reload.read(first).cart,a.cart);assert.equal(await db.get(second),undefined);
});

test('large images bypass Web Storage quota and retain original bytes as Blobs',async()=>{
 const base=storage(),s={...base,setItem:(k,v)=>{if(v.length>1500)throw Error('quota');base.setItem(k,v);}},db=images();
 const store=createTrayStore(s,db),large='data:image/png;base64,'+Buffer.alloc(10000,3).toString('base64');
 const draft={cart:[{product_id:1,quantity:2}],preview:{image:large},sourceImage:large};
 assert.equal(await store.save(first,draft),'');assert.deepEqual(store.read(first),draft);
 assert.equal((await db.get(first)).source.size,10000);assert(s.getItem(trayKey(first,'draft')).length<1500);
});

test('legacy migration keeps its only copy on failure and strips base64 only after commit',async()=>{
 const s=storage(),db=images(),legacy={cart:[{product_id:2,quantity:2}],sourceImage:image,preview:{image,items:[]}};
 const raw=JSON.stringify(legacy);s.setItem(trayKey(first,'draft'),raw);
 const failed=createTrayStore(s,{...db,put:async()=>{throw Error('full');}});
 assert.match((await failed.restore(first)).warning,/기존.*보존/);assert.equal(s.getItem(trayKey(first,'draft')),raw);
 const recovered=createTrayStore(s,db);assert.equal((await recovered.restore(first)).warning,'');
 assert(!s.getItem(trayKey(first,'draft')).includes('data:image'));assert.equal(await (await db.get(first)).source.text(),'first');
});

test('failed image writes keep memory, cart metadata and a clear restore warning',async()=>{
 const s=storage(),db={get:async()=>{throw Error('disabled');},put:async()=>{throw Error('full');},delete:async()=>{throw Error('disabled');}};
 const store=createTrayStore(s,db),draft={cart:[{product_id:1,quantity:3}],sourceImage:image};
 assert.match(await store.save(first,draft),/실패/);assert.equal(store.read(first),draft);
 const restored=await createTrayStore(s,db).restore(first);assert.deepEqual(restored.draft.cart,draft.cart);assert.match(restored.warning,/열 수 없습니다/);
});

test('queued writes never resurrect a reset or overwrite a newer snapshot',async()=>{
 const s=storage(),db=images(),store=createTrayStore(s,db);
 await Promise.all([store.save(first,{cart:[{product_id:1,quantity:1}],sourceImage:image}),store.save(first,{cart:[{product_id:1,quantity:5}],sourceImage:image})]);
 assert.equal((await db.get(first)).metadata.cart[0].quantity,5);
 const pending=store.save(first,{cart:[{product_id:1,quantity:7}],sourceImage:image});await store.clear(first);await pending;
 const restored=await createTrayStore(s,db).restore(first);assert(!restored.draft.cart?.length);assert(!restored.draft.sourceImage);
});


test('temporary image read failure does not overwrite persisted assets during cart edits',async()=>{
 const s=storage(),db=images();await createTrayStore(s,db).save(first,{cart:[{product_id:1,quantity:2}],sourceImage:image});
 const original=await db.get(first);
 const failed=createTrayStore(s,{...db,get:async()=>{throw Error('temporarily unavailable');}});
 const restored=await failed.restore(first);
 await failed.save(first,{...restored.draft,cart:[{product_id:1,quantity:4}]});
 assert.equal(await db.get(first),original);
 const recovered=await createTrayStore(s,db).restore(first);assert.equal(recovered.draft.cart[0].quantity,4);assert.match(recovered.draft.sourceImage,/^blob:/);
});

test('failed reset retains the previous draft instead of silently clearing a cart',async()=>{
 const s=storage(),db=images(),store=createTrayStore(s,{...db,delete:async()=>{throw Error('failed');}});
 await store.save(first,{cart:[{product_id:1,quantity:2}],sourceImage:image});const old=s.getItem(trayKey(first,'draft'));
 assert.match(await store.clear(first),/기존 트레이는 유지/);assert.equal(s.getItem(trayKey(first,'draft')),old);assert.equal(store.read(first).cart[0].quantity,2);
});
