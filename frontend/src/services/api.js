export async function api(path, options = {}) {
  const connectionHint = 'BAKEVISION 시작 창을 확인하세요. 서버가 꺼졌다면 start_bakevision.bat를 실행한 뒤 새로고침하세요.';
  let response;
  try { response = await fetch(`/api${path}`, options); }
  catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error(`서버 요청을 완료하지 못했습니다. ${connectionHint}`);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const proxyFailure = [500, 502, 503, 504].includes(response.status) && !data.error?.message;
    const error = new Error(data.error?.message || (proxyFailure
      ? `API 응답을 받지 못했습니다 (HTTP ${response.status}). ${connectionHint}`
      : `요청 실패 (${response.status})`));
    error.code = data.error?.code;
    throw error;
  }
  return data;
}
export const post = (path, data) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
export const money = (value) => `${Number(value).toLocaleString('ko-KR')}원`;
export const dateQuery = (start, end) => `?${new URLSearchParams({ ...(start && { start_date: start }), ...(end && { end_date: end }) })}`;
