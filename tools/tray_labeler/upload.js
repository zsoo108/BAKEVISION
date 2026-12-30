async function refreshCoverage(){try{const v=await api('/api/summary');$('coverage-total').textContent=`업로드 ${v.images}장 · 학습 ${v.splits.train.images} / 검증 ${v.splits.val.images} / 독립 테스트 ${v.splits.test.images}장 · 학습 최종 승인 0장`;$('coverage-rows').innerHTML=v.classes.map(c=>`<tr><td>${c.class_id} · ${esc(c.display_name)}</td>${['train','val','test'].map(s=>`<td>${v.splits[s].completed_objects[c.class_id]||0}</td>`).join('')}</tr>`).join('');}catch(e){message('확보 현황 조회 실패: '+e.message,true);}}
$('refresh-coverage').onclick=refreshCoverage;
const uploadFields=['tray-file','scene-group','photo-author','upload-split','scene-type','own-photo','photo-rights'];
let uploadBusy=false,previewToken=0,previewURL=null,previewProblem='',previewLoading=false;
function uploadFeedback(text,error=false){const out=$('upload-status');out.textContent=text;out.style.color=error?'#b42318':'';out.setAttribute('role',error?'alert':'status');message(text,error);}
function uploadValues(){return {file:$('tray-file').files[0],scene_group:$('scene-group').value.trim(),author:$('photo-author').value.trim(),split:$('upload-split').value,scene_type:$('scene-type').value,own_photo:$('own-photo').checked,rights_confirmed:$('photo-rights').checked};}
function uploadProblems(v){const p=[];if(!v.file)p.push(['tray-file','사진을 선택하세요.']);else{if(!v.file.size)p.push(['tray-file','빈 파일입니다.']);if(v.file.size>15000000)p.push(['tray-file','사진은 최대15MB입니다.']);if(v.file.type&&v.file.type.startsWith('image/')&&!['image/jpeg','image/png'].includes(v.file.type))p.push(['tray-file','JPG/PNG만 지원합니다. HEIC/WebP는 변환한 사본을 선택하세요.']);}if(!/^[A-Za-z0-9_-]{3,80}$/.test(v.scene_group))p.push(['scene-group','촬영 그룹: 영문·숫자·_·- 3~80자 (예: tray_20261117_01)']);if(!v.author||v.author.length>100)p.push(['photo-author','촬영자 별칭을 입력하세요.']);if(!['train','val','test'].includes(v.split))p.push(['upload-split','학습·검증·독립 테스트 중 하나를 선택하세요.']);if(!['mixed','same','single','unknown'].includes(v.scene_type))p.push(['scene-type','장면 유형을 선택하세요.']);if(!v.own_photo)p.push(['own-photo','본인 촬영 확인을 체크하세요.']);if(!v.rights_confirmed)p.push(['photo-rights','사용권 확인을 체크하세요.']);if(previewProblem)p.push(['tray-file',previewProblem]);return p;}
function highlightUpload(problems){uploadFields.forEach(id=>$(id).setAttribute('aria-invalid',problems.some(p=>p[0]===id)?'true':'false'));}
function updateUploadHints(){if(uploadBusy)return;const p=uploadProblems(uploadValues());highlightUpload(p);const out=$('upload-hint');out.textContent=p.length?'필수 입력: '+p.map(x=>x[1]).join(' / '):previewLoading?'사진 미리보기를 읽는 중입니다.':'필수 항목 입력 완료. 사진 등록을 누르세요.';}
$('tray-file').onchange=()=>{
 const file=$('tray-file').files[0],token=++previewToken;if(previewURL)URL.revokeObjectURL(previewURL);previewURL=null;previewProblem='';previewLoading=false;$('upload-preview').hidden=true;$('upload-preview-info').textContent='';
 if(!file){updateUploadHints();return;}
 $('upload-preview-info').textContent=`${file.name} · ${(file.size/1000000).toFixed(2)}MB`;
 if(uploadProblems(uploadValues()).some(x=>x[0]==='tray-file')){updateUploadHints();return;}
 previewURL=URL.createObjectURL(file);previewLoading=true;const probe=new Image();probe.onload=()=>{if(token!==previewToken)return;previewLoading=false;if(probe.naturalWidth*probe.naturalHeight>20000000)previewProblem='사진은 최대2,000만화소입니다. 크기를 줄인 사본을 선택하세요.';else{$('upload-preview').src=previewURL;$('upload-preview').hidden=false;}$('upload-preview-info').textContent+=` · ${probe.naturalWidth}×${probe.naturalHeight}px`;updateUploadHints();};probe.onerror=()=>{if(token!==previewToken)return;previewLoading=false;previewProblem='사진을 읽을 수 없습니다. JPG/PNG 파일을 다시 선택하세요.';updateUploadHints();};probe.src=previewURL;updateUploadHints();
};
uploadFields.filter(id=>id!=='tray-file').forEach(id=>$(id).addEventListener('input',updateUploadHints));
function setUploadBusy(value){uploadBusy=value;$('upload-photo').disabled=value;uploadFields.forEach(id=>$(id).disabled=value);$('upload-photo').textContent=value?'등록 처리 중…':'사진 등록 · 라벨링 시작';}
$('upload-photo').onclick=async event=>{
 event?.preventDefault();if(uploadBusy||!canLeave())return;
 const v=uploadValues(),problems=uploadProblems(v);highlightUpload(problems);
 if(problems.length){uploadFeedback('등록하지 못했습니다. '+problems.map(p=>p[1]).join(' / '),true);$(problems[0][0]).focus();$('upload-status').scrollIntoView({block:'nearest'});return;}
 if(previewLoading){uploadFeedback('사진 미리보기를 읽는 중입니다. 잠시 후 다시 눌러 주세요.');return;}
 setUploadBusy(true);uploadFeedback('사진을 읽고 있습니다…');let timer;
 try{
  const encoded=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);reader.onerror=()=>reject(Error('사진 파일을 읽지 못했습니다. 다시 선택하세요.'));reader.readAsDataURL(v.file);});
  uploadFeedback('서버에 사진을 등록하는 중입니다…');const controller=new AbortController();timer=setTimeout(()=>controller.abort(),30000);
  const res=await fetch('/api/upload',{method:'POST',headers:{'Content-Type':'application/json'},signal:controller.signal,body:JSON.stringify({filename:v.file.name,image_base64:encoded,scene_group:v.scene_group,author:v.author,split:v.split,scene_type:v.scene_type,own_photo:v.own_photo,rights_confirmed:v.rights_confirmed})});
  let added;try{added=await res.json();}catch{throw Error(`서버 응답을 읽지 못했습니다 (HTTP ${res.status}).`);}
  if(!res.ok){const e=Error(added.error||`등록 실패 (HTTP ${res.status})`);e.fields=added.fields||[];e.request_id=added.request_id;throw e;}
  if(!added.id)throw Error('서버가 등록된 사진 ID를 반환하지 않았습니다.');
  dirty=false;uploadFeedback('등록 완료. 라벨링 화면을 여는 중입니다…');location.href='/?image='+encodeURIComponent(added.id)+'&uploaded=1';
 }catch(e){if(e.fields?.length)highlightUpload(e.fields.map(id=>[id,'']));const reason=e.name==='AbortError'?'응답이30초를 넘었습니다. 새로고침 후 등록 목록을 먼저 확인하고 재시도하세요.':(e.name==='TypeError'&&String(e.message).includes('fetch')?'서버에 연결할 수 없습니다. 8769 서버 실행 여부를 확인하세요.':e.message||'서버 연결을 확인하세요.');uploadFeedback('업로드 실패: '+reason+(e.request_id?` (확인번호 ${e.request_id})`:''),true);$('upload-status').scrollIntoView({block:'nearest'});}finally{clearTimeout(timer);setUploadBusy(false);}
};
$('upload-ready').textContent='등록 버튼 연결 완료';updateUploadHints();
async function exportPartition(split){try{if(dirty){message('현재 라벨을 먼저 저장하세요.',true);return;}const r=await fetch(`/api/export/${split}.zip`);if(!r.ok){const e=await r.json();throw Error(e.error||'내보내기 실패');}const blob=await r.blob(),link=document.createElement('a'),url=URL.createObjectURL(blob);link.href=url;link.download=`real-tray-${split}-reviewed-draft.zip`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);message(`${split} 전용 초안 ZIP 요청 완료. 최종 학습 승인은 별도입니다.`);}catch(e){message(e.message,true);}}
$('val-zip').onclick=()=>exportPartition('val');$('test-zip').onclick=()=>exportPartition('test');
const saveReview=save;$('save').onclick=async()=>{await saveReview();await refreshCoverage();};
refreshCoverage();
