/* Usage: node tests/browser/tagged_table_studio.cjs LOOPBACK_STUDIO OUTPUT_DIR */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.DVIDIA_PLAYWRIGHT_MODULE || path.join(__dirname, '../../viewer/node_modules/playwright'));
const fixtures = path.resolve(__dirname, '../../examples/tagged-table');

async function submit(page, id) {
  await page.locator('#' + id).click();
  await page.waitForFunction(() => !document.querySelector('#source').disabled, undefined, {timeout:120000});
}

async function run(url, output) {
  assert(['127.0.0.1','localhost'].includes(new URL(url).hostname), 'Use a dedicated loopback Training Studio.');
  const browser = await chromium.launch({executablePath:process.env.DVIDIA_BROWSER_EXECUTABLE});
  try {
    await fs.mkdir(output, {recursive:true});
    const results = [];
    for (const width of [1120,390]) {
      const page = await browser.newPage({viewport:{width,height:900}});
      const errors = [];
      page.on('pageerror', err => errors.push(err.message));
      await page.goto(url);
      await page.getByRole('link', {name:'Remember and tidy a table'}).click();
      await page.locator('#source').selectOption('photo');
      const photo = page.getByLabel('Photo on this computer');
      await photo.fill(path.join(fixtures,'reference.png'));
      await page.getByLabel('Table survey file').fill(path.join(fixtures,'survey.json'));
      await submit(page,'remember');
      const alert = page.getByRole('alert');
      assert.equal(await alert.isVisible(),false,await page.locator('#error').textContent());
      assert.match(await page.locator('#reference-text').textContent(), /From the tagged photo · A in left · B in center · C in right/);
      await photo.fill(path.join(fixtures,'example.png'));
      const receipt = async () => {
        assert.equal(await alert.isVisible(),false,await page.locator('#error').textContent());
        assert.equal(await page.locator('#outcome').isVisible(),true);
        return JSON.parse(await page.locator('#record').textContent());
      };
      await submit(page,'preview');
      const preview = await receipt();
      assert.equal(preview.executed,false);
      assert.deepEqual(preview.plan.moves,[{object:'C', from:'buffer', to:'right'}]);
      await submit(page,'tidy');
      const moved = await receipt();
      assert.equal(moved.result.status,'completed');
      assert.equal(moved.result.success,true);
      assert.deepEqual(moved.result.moves[0].requested, preview.plan.moves[0]);
      assert.equal(moved.result.moves.length,1);
      assert.equal(moved.result.moves[0].verified,true);
      assert.equal(moved.reference_id,preview.reference_id);
      const fileMotion = moved.photo_intake.file_to_first_motion_ms;
      assert(Number.isFinite(fileMotion) && fileMotion >= moved.result.time_to_first_move_ms && fileMotion > 0);
      assert.match(await page.locator('#metrics').innerText(), /Photo to first simulated motion/);
      await page.waitForFunction(() => ['first-image','run-image'].every(id=>document.getElementById(id).naturalWidth === 320));
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.screenshot({path:path.join(output,width + '-photo.png'),fullPage:true});
      await photo.fill(path.join(fixtures,'missing-for-browser-check.png'));
      await submit(page,'preview');
      assert.equal(await alert.isVisible(),true);
      assert.equal(await page.locator('#outcome').isVisible(),false);
      await photo.fill(path.join(fixtures,'reference.png'));
      await submit(page,'tidy');
      const tidy = await receipt();
      assert.equal(tidy.reference_id,preview.reference_id);
      assert.equal(tidy.result.status,'tidy');
      assert.deepEqual(tidy.result.moves,[]);
      assert.equal(tidy.photo_intake.file_to_first_motion_ms,null);
      assert.deepEqual(errors,[]);
      results.push({width, preview_moves:preview.plan.moves, placement:moved.result.status,
        run_id:moved.id, reference_id:moved.reference_id,
        scene_setup:moved.scene_setup, import_wall_ms:moved.photo_intake.import_wall_ms,
        file_to_first_motion_ms:fileMotion, tidy:tidy.result.status, tidy_moves:tidy.result.moves.length,
        recovered_after_missing_file:true, horizontal_overflow:false, page_errors:errors});
      await page.close();
    }
    await fs.writeFile(path.join(output,'checks.json'),JSON.stringify({browser:browser.version(),results},null,2)+'\n');
    console.log(JSON.stringify(results));
  } finally { await browser.close(); }
}
run(...process.argv.slice(2)).catch(err=>{ console.error(err);process.exitCode=1; });
