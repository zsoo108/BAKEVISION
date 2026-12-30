async function dataURL(image) {
  if(!image)return null;
  if(image.startsWith('data:image/'))return image;
  const blob=await (await fetch(image)).blob();
  return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error('테스트 사례 이미지를 읽을 수 없습니다.'));reader.readAsDataURL(blob);});
}
export async function exportDetectionCase(trayId,source,preview,confidence) {
  const sample={schema_version:1,recorded_at:new Date().toISOString(),tray_id:trayId,
    model_path:'models/best.pt',confidence_threshold:confidence,
    purpose:'YOLO 개선용 사용자 검토 사례; 정답 라벨이나 학습 승인 데이터가 아닙니다.',
    ground_truth:null,original_image:await dataURL(source),
    detection_result:{...preview,image:await dataURL(preview.image)}};
  const link=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(sample,null,2)],{type:'application/json'}));
  link.href=url;link.download=`bakevision-yolo-case-${Date.now()}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
