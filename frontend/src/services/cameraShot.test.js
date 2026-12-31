import test from 'node:test';
import assert from 'node:assert/strict';
import { captureFrame } from './cameraShot.js';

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
