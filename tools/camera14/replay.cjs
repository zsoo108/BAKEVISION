// Local Chrome fake video device -> actual POS UI -> local recognition API.
// Run from AI_Bakery_POS after preparing Y4M inputs. No file upload control or mocked API.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const [inputs, output, mode = 'auto', ...names] = process.argv.slice(2);
const base = 'http://127.0.0.1:' + Number(process.env.CAMERA_TEST_PORT || 5174) + '/';
const cases = JSON.parse(fs.readFileSync(path.join(inputs, 'cases.json')));
const build = process.env.CAMERA_TEST_BUILD;
const write = (file, value) => fs.writeFileSync(path.join(output, file + '.json'), JSON.stringify(value), {flag:'wx'});

async function replay({name, truth}) {
  const clip = path.resolve(inputs, name + '.y4m');
  assert(fs.existsSync(clip));
  const browser = await chromium.launch({channel:'chrome', headless:true, args:[
    '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
    '--use-file-for-fake-video-capture=' + clip
  ]});
  try {
    const page = await browser.newPage({viewport:{width:1366,height:850}});
    page.setDefaultTimeout(18000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    let shots = 0;
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin !== new URL(base).origin) return route.abort();
      if (url.pathname.startsWith('/api/')) {
        if (!['/api/products','/api/detect','/api/detect/dino-clip'].includes(url.pathname)) {
          errors.push('blocked ' + url.pathname);
          return route.abort();
        }
        if (url.pathname === '/api/detect/dino-clip') shots++;
      }
      if (build && url.href === base) return route.fulfill({path:path.join(build,'index.html')});
      if (build && url.pathname.startsWith('/assets/')) return route.fulfill({path:path.join(build,'assets',path.basename(url.pathname))});
      return route.continue();
    });
    const btn = label => page.getByRole('button', {name:label,exact:typeof label==='string'});
    await page.goto(base);
    const shot = page.waitForResponse(r=>r.url().endsWith('/api/detect/dino-clip'),{timeout:135000});
    shot.catch(()=>{});
    if (mode === 'auto') {
      await btn('14종 자동 촬영').click();
    } else {
      const quick = page.waitForResponse(r=>r.url().endsWith('/api/detect'),{timeout:45000});
      quick.catch(()=>{});
      await btn(/^카메라 시작/).click();
      const live = await (await quick).json();
      if (!live.detections) throw Error('No quick detector response');
      write(name+'-yolo', {detections:live.detections, width:live.width, height:live.height});
      await btn('촬영 후 정밀 인식').click();
    }
    const response = await shot;
    const result = await response.json();
    if (!response.ok()) throw Error('Recognition HTTP ' + response.status() + ' ' + result.error?.code);
    const {detections, width, height, metrics, warnings} = result;
    assert.deepEqual([width,height],[960,720]);
    const cart = await page.locator('.cart .card-head .badge').innerText();
    if (detections.length) {
      const dialog = page.getByRole('dialog',{name:'인식 결과 검수'});
      await dialog.waitFor();
      assert.equal(await dialog.locator('.detection-review li').count(), detections.length);
      for (const d of detections.filter(d=>d.camera_view_changed || d.camera_alternative || d.camera_count_review)) {
        assert(await btn('상품 확정').isDisabled());
        assert(await btn('박스 '+d.detection_id+' 승인').isVisible());
        if (d.camera_count_review) {
          const row = dialog.locator('.detection-review li').filter({has:btn('박스 '+d.detection_id+' 승인')});
          assert(await row.getByText('수량 확인 · 겹친 박스 보정').isVisible());
        }
        const alt = d.camera_alternative;
        if (alt) assert(await btn('박스 '+d.detection_id+' '+alt.name+' 선택').isVisible());
      }
    } else {
      await page.getByRole('alert').filter({hasText:'빵을 찾지'}).waitFor();
    }
    assert.equal(cart,'0종 · 0개');
    assert.equal(shots,1);
    assert.deepEqual(errors,[]);
    write(name,{detections,width,height,metrics,warnings});
    console.log(name,truth.map(t=>t.class_id).join('/'),'->',detections.map(d=>(d.class_id??'?')+(d.needs_review?'*':'')).join('/'),Math.round(metrics.inference_ms)+'ms');
  } finally { await browser.close(); }
}
(async()=>{
  assert(['auto','manual'].includes(mode));
  fs.mkdirSync(output,{recursive:true});
  for (const row of cases) {
    if (names.length && !names.includes(row.name)) continue;
    if (!fs.existsSync(path.join(output,row.name+'.json'))) await replay(row);
  }
})().catch(e=>{console.error(e.message);process.exitCode=1});
