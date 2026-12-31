// Copy the current pixels before stopping the stream. The YOLO response may belong
// to an older frame, and its annotated image must never be sent for classification.
export function captureFrame(video, canvas) {
  if (!video?.videoWidth || !video.videoHeight || video.readyState < 2) {
    throw new Error('카메라 영상이 준비되면 다시 촬영하세요.');
  }
  const scale = Math.min(1, 1600 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('촬영을 지원하지 않는 브라우저입니다. 사진 업로드를 사용하세요.');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => {
      if (!blob?.size) reject(new Error('사진을 만들지 못했습니다. 다시 촬영하세요.'));
      else resolve(blob);
    }, 'image/jpeg', .92);
  });
}

// Framing hints are advisory. Rectangular detections do not prove the breads touch.
export function cameraLayout(rows, width, height) {
  if (![width, height].every(n => Number.isFinite(n) && n > 0)) return null;
  const edge = [], close = new Set(), valid = [];
  for (const { detection, id } of rows) {
    const box = detection.box;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) continue;
    const [left, top, right, bottom] = box;
    const side = Math.min(right-left, bottom-top);
    if (side <= 0 || right <= 0 || bottom <= 0 || left >= width || top >= height) continue;
    if (Math.min(left, top, width-right, height-bottom) <= Math.min(width, height) * .01) {
      edge.push(id);
    }
    for (const other of valid) {
      const dx = Math.max(0, left-other.right, other.left-right);
      const dy = Math.max(0, top-other.bottom, other.top-bottom);
      if (Math.hypot(dx, dy) <= Math.min(side, other.side) * .05) {
        close.add(other.id);
        close.add(id);
      }
    }
    valid.push({id, left, top, right, bottom, side});
  }
  return edge.length || close.size ? { edge, close: [...close] } : null;
}

// Sample only a thumbnail in the browser. Compare to the start of the hold
// as well as watching video time, so slow drift and a stalled stream don't fire.
export function createStillnessCheck() {
  let anchor, since, last;
  return (pixels, seconds) => {
    if (!Number.isFinite(seconds) || seconds === last) return false;
    if (seconds < last || seconds - last > .6) anchor = null;
    last = seconds;
    const gray = new Uint8Array(pixels.length / 4);
    let dark = 255, bright = 0, total = 0, changed = 0;
    for (let i=0; i<gray.length; i++) {
      const p = i*4;
      const value = (pixels[p] + 2*pixels[p+1] + pixels[p+2]) >> 2;
      gray[i] = value;
      dark = Math.min(dark, value);
      bright = Math.max(bright, value);
      if (anchor) {
        const diff = Math.abs(value - anchor[i]);
        total += diff;
        if (diff > 20) changed++;
      }
    }
    if (bright - dark < 24) {
      anchor = null;
      return false;
    }
    if (!anchor || anchor.length !== gray.length || total > 6*gray.length || changed > .02*gray.length) {
      since = seconds;
      anchor = gray;
      return false;
    }
    return seconds - since >= 1.2;
  };
}

export function watchCamera(video, takeShot, onError) {
  const canvas = document.createElement('canvas');
  canvas.width = 48;
  canvas.height = 36;
  const context = canvas.getContext('2d', {willReadFrequently:true});
  const ready = createStillnessCheck();
  const timer = setInterval(()=>{
    if (!video?.videoWidth || video.readyState < 2 || video.paused || document.hidden) return;
    try {
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      if (!ready(context.getImageData(0,0,canvas.width,canvas.height).data, video.currentTime)) return;
      clearInterval(timer);
      takeShot();
    } catch {
      clearInterval(timer);
      onError();
    }
  }, 200);
  return ()=>clearInterval(timer);
}
