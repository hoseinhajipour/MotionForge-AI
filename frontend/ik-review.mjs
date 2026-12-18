import {chromium} from 'playwright-core'
import fs from 'node:fs'
const dir='../storage/run/',clips=[0,0,1,1].map(i=>JSON.parse(fs.readFileSync(dir+'four'+i+'.json')))
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
const p=await browser.newPage()
p.on('pageerror',console.log);p.on('console',m=>console.log(m.text().slice(0,140)))
await p.route('**/actor.glb',r=>r.fulfill({path:'../characters/ch01.glb'}))
await p.route('**/second.glb',r=>r.fulfill({path:'../characters/char02-mixamo-rig.glb'}))
await p.goto('http://127.0.0.1:5173/ik-review.html')
await p.evaluate(c=>window.clips=c,clips)
await p.waitForFunction(()=>window.setup!==undefined)
const report=await p.evaluate(()=>setup())
console.log(JSON.stringify(report))
fs.writeFileSync(dir+'ik-stats.json',JSON.stringify(report,null,2))
let k=0
for(const [i,m] of clips.entries())for(let f=0;f<m.frame_count;f+=+process.argv[2]){
const s=await p.evaluate(([i,f])=>draw(i,f),[i,f])
fs.writeFileSync(dir+'ik'+process.argv[2]+'-'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
}finally{await browser.close()}
