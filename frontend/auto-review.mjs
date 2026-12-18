import {chromium} from 'playwright-core'
import fs from 'node:fs'
const dir='../storage/run/',clips=[0,0,1,1].map(i=>JSON.parse(fs.readFileSync(dir+'four'+i+'.json')))
// Strip the known single-mesh ch01 fixture before giving it to the editor.
const raw=fs.readFileSync('../characters/ch01.glb')
const end=20+raw.readUInt32LE(12)
const model=JSON.parse(raw.subarray(20,end).toString())
model.nodes=[{mesh:0}]
model.scenes=[{nodes:[0]}]
delete model.skins
delete model.animations
for(const prim of model.meshes[0].primitives){
 delete prim.attributes.JOINTS_0
 delete prim.attributes.WEIGHTS_0
}
const json=Buffer.from(JSON.stringify(model))
const plain=Buffer.concat([raw.subarray(0,20),json,Buffer.alloc((4-json.length%4)%4,32),raw.subarray(end)])
plain.writeUInt32LE(plain.length,8)
plain.writeUInt32LE(plain.length-20-raw.length+end,12)
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
const p=await browser.newPage()
p.on('pageerror',console.log);p.on('console',m=>console.log(m.text().slice(0,140)))
await p.route('**/actor.glb',r=>r.fulfill({body:plain}))
await p.route('**/second.glb',r=>r.fulfill({path:'../characters/char02-no-rig.glb'}))
await p.goto('http://127.0.0.1:5173/auto-review.html')
await p.evaluate(c=>window.clips=c,clips)
await p.waitForFunction(()=>window.setup!==undefined)
const report=await p.evaluate(()=>setup())
console.log(JSON.stringify(report))
for(let j=0;j<2;j++)fs.writeFileSync('../storage/AutoRig4-'+(j+1)+'.glb',Buffer.from(await p.evaluate(j=>files[j],j),'base64'))
const step=Number(process.argv[2]??1)
if(!Number.isInteger(step)||step<1)throw Error('Invalid frame step')
let k=0
for(const [i,m] of clips.entries())for(let f=0;f<m.frame_count;f+=+step){
const s=await p.evaluate(([i,f])=>draw(i,f),[i,f])
fs.writeFileSync(dir+'auto'+step+'-'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
}finally{await browser.close()}
