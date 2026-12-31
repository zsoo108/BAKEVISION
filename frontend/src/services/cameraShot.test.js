import test from 'node:test';
import assert from 'node:assert/strict';
import { cameraLayout, captureFrame, createStillnessCheck } from './cameraShot.js';

test('capture copies the current raw frame before the stream stops, with no upscaling', async () => {
  for (const [w, h, outW, outH] of [[500, 375, 500, 375], [1080, 1920, 900, 1600]]) {
    const video = { videoWidth:w, videoHeight:h, readyState:2 };
    let drawn, finish;
    const canvas = {
      getContext: () => ({drawImage: (...args) => { drawn=args; }}),
      toBlob(callback, type) { assert.equal(type, 'image/jpeg'); finish=callback; },
    };
    const pending = captureFrame(video, canvas);
    assert.deepEqual(drawn, [video, 0, 0, outW, outH]);
    assert.deepEqual([canvas.width, canvas.height], [outW, outH]);
    video.readyState=0;
    const blob = new Blob(['sample'], {type:'image/jpeg'});
    finish(blob);
    assert.equal(await pending, blob);
  }
});

test('no usable frame or failed encoding does not produce an upload', async () => {
  const video = {videoWidth:640, videoHeight:480, readyState:1};
  assert.throws(() => captureFrame(video, {}), /준비/);
  video.readyState=2;
  assert.throws(() => captureFrame(video, {getContext:()=>null}), /지원/);
  for (const result of [null, new Blob()]) {
    const canvas = {getContext:()=>({drawImage(){}}), toBlob:done=>done(result)};
    await assert.rejects(captureFrame(video, canvas), /사진을 만들지/);
  }
});

const row = (id, box) => ({id, detection: {box}});

test('camera spacing advice uses relative box size and never changes the result', () => {
  const rows = [row(9,[20, 30, 100, 110]),row(4,[104, 35, 184, 115]),row(1,[190, 30, 270, 110])];
  const original = structuredClone(rows);
  const hint = {edge:[], close:[9,4]};
  assert.deepEqual(cameraLayout(rows, 300, 180), hint);
  assert.deepEqual(cameraLayout(rows.map(r=>row(r.id, r.detection.box.map(x=>x*3))),900,540), hint);
  assert.deepEqual(rows,original);
  assert.equal(cameraLayout([rows[0],rows[2]],300,180),null);
  assert.equal(cameraLayout([rows[0],row(8,[103,113,183,193])],300,210),null);
});

test('framing hints distinguish the frame edge and nested boxes, and skip invalid rows', () => {
  const outer = row(2,[2,10,150,130]), inner = row(8,[25,40,120,110]);
  assert.deepEqual(cameraLayout([outer,inner],300,200),{edge:[2],close:[2,8]});
  assert.deepEqual(cameraLayout([outer],300,200),{edge:[2],close:[]});
  assert.equal(cameraLayout([inner],300,200),null);
  assert.equal(cameraLayout([],300,200),null);
  assert.equal(cameraLayout([outer],null,200),null);
  assert.equal(cameraLayout([row(1,[]),row(2,[2,4,NaN,6]),row(3,[8,0,5,6])],300,200),null);
});

function frame(level=60) {
  return Uint8ClampedArray.from({length:400}, (_,i)=>i%4===3 ? 255 : i<200 ? level : level+70);
}

test('auto capture needs a stable moving video clock and tolerates slight noise', () => {
  const ready = createStillnessCheck();
  for (const t of [0,.2,.4,.6,.8,1]) assert.equal(ready(frame(60+Math.round(t*3)),t),false);
  assert.equal(ready(frame(),1.25),true);
  assert.equal(ready(frame(),1.25),false);
  assert.equal(ready(frame(),3),false);
  assert.equal(ready(frame(),.1),false);
});

test('blank video, motion and slow movement cannot trigger automatic analysis', () => {
  const ready = createStillnessCheck();
  for (let i=0;i<10;i++) assert.equal(ready(new Uint8Array(400),i*.2),false);
  for (let i=0;i<10;i++) assert.equal(ready(frame(60+i*2),2+i*.2),false);
  const moved = frame(78);
  moved.fill(200,0,16);
  assert.equal(ready(moved,4),false);
  assert.equal(ready(moved,4.5),false);
  assert.equal(ready(moved,5),false);
  assert.equal(ready(moved,5.25),true);
});
