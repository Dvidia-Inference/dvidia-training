/* node table_capture_studio.cjs LOOPBACK_URL EXTRACTED_EXAMPLES_DIR OUTPUT_DIR */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.DVIDIA_PLAYWRIGHT_MODULE || path.join(__dirname, '../../viewer/node_modules/playwright'));

async function test(url, examples, output) {
  assert(['127.0.0.1','localhost'].includes(new URL(url).hostname));
  const browser = await chromium.launch({executablePath:process.env.DVIDIA_BROWSER_EXECUTABLE});
  const results = [];
  try {
    await fs.mkdir(output,{recursive:true});
    for (const width of [1120,390]) {
      const page = await browser.newPage({viewport:{width,height:900}});
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      await page.goto(new URL('/table', url).href);
      await page.getByLabel('Source', {exact:true}).selectOption('camera');
      assert(await page.getByRole('button',{name:'Capture table'}).isDisabled());
      await page.getByLabel('Source', {exact:true}).selectOption('replay');
      await page.getByLabel('Table survey file').fill(path.resolve(examples,'survey.json'));
      async function selectFrames(set, repeat) {
        const paths = [1,2,3].map(n => path.resolve(examples,set,String(repeat ? 1 : n).padStart(2,'0')+'.png'));
        await page.getByLabel('Recorded PNG paths in order').fill(paths.join('\n'));
        assert(await page.locator('#preview').isDisabled());
        await act('capture-button');
      }
      async function act(id) {
        await page.locator('#'+id).click();
        await page.waitForFunction(()=>!document.querySelector('#source').disabled,undefined,{timeout:120000});
      }
      await selectFrames('tidy',false);
      assert.match(await page.locator('#capture-feedback').innerText(), /Verified · A in left/);
      await act('remember');
      assert.match(await page.locator('#reference-text').innerText(), /From the verified capture/);
      await selectFrames('shuffled',false);
      assert(await page.locator('#remember').isDisabled());
      await act('preview');
      const preview = JSON.parse(await page.locator('#record').textContent());
      assert.deepEqual(preview.plan.moves,[{object:'C',from:'buffer',to:'right'}]);
      assert.equal(preview.photo_intake.capture_source,'replay');
      assert.match(preview.photo_intake.capture_record_sha256,/^[0-9a-f]{64}$/);
      await act('tidy');
      const run = JSON.parse(await page.locator('#record').textContent());
      assert.equal(run.photo_intake.capture_id,preview.photo_intake.capture_id);
      assert.equal(run.result.success,true);
      assert.equal(run.result.native_score.critical_contact_native_ticks,0);
      const original = await page.request.get(new URL('/api/table/state/'+preview.photo_intake.capture_id,url).href);
      assert.equal((await original.json()).capture.record_sha256, preview.photo_intake.capture_record_sha256);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
      await page.screenshot({path:path.join(output,width+'-capture.png'),fullPage:true});
      await selectFrames('shuffled',true);
      assert.match(await page.locator('#capture-feedback').innerText(),/repeat identical pixels/);
      assert(await page.locator('#tidy').isDisabled());
      assert(await page.locator('#preview').isDisabled());
      await selectFrames('tidy',false);
      await act('preview');
      assert.deepEqual(JSON.parse(await page.locator('#record').textContent()).plan.moves,[]);
      assert.deepEqual(errors,[]);
      results.push({width, verified_placement:true, duplicate_refused:true, recovered:true, errors});
      await page.close();
    }
    await fs.writeFile(path.join(output,'checks.json'),JSON.stringify(results,null,2)+'\n');
    console.log(JSON.stringify(results));
  } finally { await browser.close(); }
}

test(...process.argv.slice(2)).catch(error=>{console.error(error);process.exitCode=1});
