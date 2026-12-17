import {chromium} from 'playwright-core';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:1366,height:840}});
page.setDefaultTimeout(18000);
const errors=[];
page.on('pageerror',err=>errors.push(err.message));
page.on('console',m=>{if(['warning','error'].includes(m.type())) console.log(m.text().slice(0,170))});
await page.route('http://127.0.0.1:8010/**',route=>route.continue({url:route.request().url().replace(':8010/',':18010/')}));
const btn=name=>page.getByRole('button',{name,exact:true});
const click=label=>page.getByTitle(label,{exact:true}).first().click();
const checkWidth=async()=>{
  for (const width of [320,768,1024,1440]) {
    await page.setViewportSize({width,height:840});
    await page.waitForTimeout(150);
    const w=await page.evaluate(()=>document.documentElement.scrollWidth);
    console.log("viewport",width,w);
    assert.ok(w<=width);
  }
};
try {
await page.goto('http://127.0.0.1:5173/');
await page.locator('.history-item').first().waitFor();
await page.waitForFunction(()=>document.querySelector('.character-thumb img')?.naturalWidth>0);
await page.waitForTimeout(1200);
await page.screenshot({path:"studio-check.png"});
await checkWidth();
await click('Next frame (→)');
await click('Last frame');
await click('First frame');
await click('Floor grid');
await click('Show skeleton');
await click('Reset camera');
await click('Focus mode');
await page.keyboard.press('Escape');
await page.getByText('AI training',{exact:true}).click();
await btn('Next').click();
await btn('Previous').click();
await page.getByLabel("Search local motion clips").fill("Walking");
await checkWidth();
await page.screenshot({path:"training-check.png"});
const expected=await page.locator('.clip-row:not(.labels) small').first().textContent();
await page.locator('[title^="Use in studio"]').first().click();
await page.getByText('Selected clip',{exact:false}).waitFor();
assert.ok((await page.locator('.settings').textContent()).includes(expected));
async function generate(){
  const req=page.waitForResponse(r=>r.url().includes('/animations/generate'));
  await btn("Generate animation").click();
  const response=await req;
  assert.ok(response.ok(), (await response.text()).slice(0,100));
  const result=await response.json();
  console.log(result.provider,result.frame_count);
  return result;
}
const one=await generate();
assert.equal(one.source_dataset_id,one && (await page.evaluate(async id=>(await (await fetch("http://127.0.0.1:8010/api/training/datasets")).json()).datasets.find(x=>x.source_name===id)?.id,expected)));
await page.locator('#prompt').fill('run');
const mood=page.getByLabel("Emotion",{exact:true});
const style=page.getByLabel("Animation style",{exact:true});
await mood.selectOption("Neutral");
await style.selectOption("realistic");
const neutral=await generate();
async function exportedRotations() {
  const pending=page.waitForEvent('download',{timeout:65000});
  await btn("Export GLB").click();
  const bytes=await readFile(await (await pending).path());
  const end=20+bytes.readUInt32LE(12);
  const doc=JSON.parse(bytes.toString("utf8",20,end));
  const anim=doc.animations[0];
  return anim.channels.filter(c=>c.target.path==="rotation").map(c=>{
    const accessor=doc.accessors[anim.samplers[c.sampler].output];
    const view=doc.bufferViews[accessor.bufferView];
    const offset=end+8+(view.byteOffset??0)+(accessor.byteOffset??0);
    return bytes.subarray(offset,offset+16*accessor.count);
  });
}
const originalTracks=await exportedRotations();
await mood.selectOption("Happy");
await page.getByLabel(/Emotion intensity/).press("End");
const happy=await generate();
const happyTracks=await exportedRotations();
await style.selectOption("cartoon");
const cartoon=await generate();
const cartoonTracks=await exportedRotations();
for (const [a,b] of [[originalTracks,happyTracks],[happyTracks,cartoonTracks]]) {
  const changed=a.filter((track,i)=>!track.equals(b[i])).length;
  console.log("Changed GLB rotation tracks",changed);
  assert.ok(changed>=3);
}
for(const [a,b] of [[neutral,happy],[happy,cartoon]]) {
  assert.equal(a.source_dataset_id,b.source_dataset_id);
  assert.deepEqual(a.root_translation,b.root_translation);
  const head=a.canonical_joints.indexOf("head");
  const delta=a.body_rotations.map((v,i)=>Math.abs(v[head][0]-b.body_rotations[i][head][0]));
  console.log(a.emotion,a.style,b.emotion,b.style,"peak head pitch delta",Math.max(...delta)*180/Math.PI);
  assert.ok(Math.max(...delta)>.02);
}
const engine=page.getByLabel("Motion source",{exact:true});
if(await engine.locator('option[value="text"]').isEnabled()){
  await engine.selectOption("text");
  assert.equal((await generate()).provider,"gen2");
  await engine.selectOption("guided");
}
await page.locator('#prompt').fill('walk then run then jump');
const sequence=await generate();
assert.equal(sequence.timeline.actions.length,3);
if(await engine.inputValue()==="guided") assert.equal(sequence.provider,"gen2-guided");
await btn('Pose editor').click();
await page.getByLabel('Joint',{exact:true}).selectOption("head");
await page.locator('.pose-panel input').first().press("ArrowRight");
const saved=page.waitForResponse(r=>r.url().endsWith('/pose'));
await page.locator('.pose-save').click();
assert.ok((await saved).ok());
await page.waitForTimeout(300);
await page.screenshot({path:'pose-check.png'});
const pending=page.waitForEvent('download',{timeout:65000});
await btn('Export GLB').click();
const dl=await pending;
const data=await readFile(await dl.path());
const gltf=JSON.parse(data.toString('utf8',20,20+data.readUint32LE(12)));
assert.ok(gltf.animations[0].channels.length>10);
console.log("GLB",data.length,gltf.animations[0].channels.length);
if (process.env.MOTIONFORGE_TEST_EXPORTS) {
  const dir=process.env.MOTIONFORGE_TEST_EXPORTS;
  await dl.saveAs(dir+"/test.glb");
  await page.getByLabel("Export format").selectOption("fbx");
  const response=page.waitForResponse(r=>r.url().endsWith("/fbx"),{timeout:100000});
  const download=page.waitForEvent("download",{timeout:110000});
  await btn("Export FBX").click();
  const converted=await response;
  assert.ok(converted.ok(),converted.ok()?"":await converted.text());
  const fbx=await download;
  assert.ok(fbx.suggestedFilename().endsWith(".fbx"));
  await fbx.saveAs(dir+"/test.fbx");
}
assert.deepEqual(errors,[]);
}finally{console.log(errors,await page.locator('footer').innerText());await browser.close()}
