import {chromium} from 'playwright-core'
import fs from 'node:fs'
const dir='../storage/run/',clips=[0,1,2].map(i=>JSON.parse(fs.readFileSync(dir+'gen5demo'+i+'.json')))
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
const p=await browser.newPage()
p.on('pageerror',console.log);p.on('console',m=>console.log(m.text().slice(0,170)))
await p.route('**/actor.glb',r=>r.fulfill({path:'../characters/ch01.glb'}))
await p.route('**/second.glb',r=>r.fulfill({path:'../characters/char02-mixamo-rig.glb'}))
await p.goto('http://127.0.0.1:5173/rig-lab.html')
await p.evaluate(c=>window.clips=c,clips)
await p.waitForFunction(()=>window.setup!==undefined)
await p.evaluate(()=>setup())
if(process.argv[2]==='export'){
 for(const fmt of ['glb','fbx']){
 const download=p.waitForEvent('download',{timeout:90000})
 console.log(fmt,await p.evaluate(f=>bake(f),fmt))
 await (await download).saveAs('../storage/Rig-Test-UE5.'+fmt)
 }
}else{
let k=0
for(let f=0;f<60;f+=+process.argv[2]){
 const s=await p.evaluate(f=>draw(-1,f),f)
 fs.writeFileSync(dir+'rig'+process.argv[2]+'-'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
for(const [i,m] of clips.entries())for(let f=0;f<m.frame_count;f+=+process.argv[2]){
const s=await p.evaluate(([i,f])=>draw(i,f),[i,f])
fs.writeFileSync(dir+'rig'+process.argv[2]+'-'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
}
}finally{await browser.close()}
