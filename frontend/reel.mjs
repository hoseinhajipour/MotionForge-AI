import {chromium} from 'playwright-core'
import fs from 'node:fs'
const dir='../storage/run/',clips=[0,1,2].map(i=>JSON.parse(fs.readFileSync(dir+'reel'+i+'.json')))
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
const p=await browser.newPage()
p.on('pageerror',console.log);p.on('console',m=>console.log(m.text()))
await p.route('**/actor.glb',r=>r.fulfill({path:'../storage/characters/10787498-f8d9-4f7a-ac2c-4eed6185734e/ch01.glb'}))
await p.goto('http://127.0.0.1:5173/reel.html')
await p.evaluate(c=>window.clips=c,clips)
await p.waitForFunction(()=>window.draw!==undefined)
let k=0
for(const [i,m] of clips.entries())for(let f=0;f<m.frame_count;f+=+process.argv[2]){
const s=await p.evaluate(([i,f])=>draw(i,f),[i,f])
fs.writeFileSync(dir+'frame'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
}finally{await browser.close()}
