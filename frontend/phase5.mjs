import {chromium} from 'playwright-core'
import fs from 'node:fs'
const dir='../storage/run/'
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
const page=await browser.newPage()
page.on('console',m=>console.log(m.text().slice(0,200)));page.on('pageerror',console.log)
for(const name of ['Ghazanfar','shervin'])await page.route('**/'+name+'.glb',r=>r.fulfill({path:'../characters/'+name+'.glb'}))
await page.goto('http://127.0.0.1:5173/phase5.html')
await page.waitForFunction(()=>window.setup!==undefined,null,{timeout:5000})
const report=await page.evaluate(m=>setup(m),JSON.parse(fs.readFileSync(dir+'four1.json')))
if(report.filter(r=>r.j===1).length!==6)throw Error('Missing phase 5 rig')
for(const r of report.filter(r=>r.j&&r.i<4)){
 if(!r.errors.every(e=>Number.isFinite(e)&&e<.065))throw Error(JSON.stringify(r))
}
console.log(report.map(r=>[r.i,r.j,...r.errors.map(e=>+(100*e).toFixed(2))]))
fs.writeFileSync(dir+'phase5.json',JSON.stringify(report,null,2))
for(let j=0;j<6;j++)fs.writeFileSync('../storage/Rig5-'+j+'.glb',Buffer.from(await page.evaluate(j=>files[j],j),'base64'))
const step=Number(process.argv[2]||1)
if(!Number.isInteger(step)||step<1)throw Error('Invalid frame step')
for(let i=0,k=0;i<8;i++)for(let f=step===90?22:0;f<90;f+=step){
const s=await page.evaluate(([i,f])=>draw(i,f),[i,f])
fs.writeFileSync(dir+'p5-'+step+'-'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
}finally{await browser.close()}



