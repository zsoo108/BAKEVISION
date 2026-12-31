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
