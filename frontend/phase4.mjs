import {chromium} from 'playwright-core'
import fs from 'node:fs'
const dir='../storage/run/',clips=[1,1,1,1,1,1].map(i=>JSON.parse(fs.readFileSync(dir+'four'+i+'.json')))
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
// Use the same plain T meshes, tilted about each shoulder, without any skin.
function incline(input,angle,shoulderY,shoulderX){
 const b=Buffer.from(input),end=20+b.readUInt32LE(12)
 const g=JSON.parse(b.subarray(20,end).toString())
 for(const prim of g.meshes[0].primitives){
   const floats=id=>{
     const a=g.accessors[id],v=g.bufferViews[a.bufferView]
     if(v.byteStride&&v.byteStride!==12)throw Error('fixture stride')
     return new Float32Array(b.buffer,b.byteOffset+end+8+(v.byteOffset||0)+(a.byteOffset||0),a.count*3)
   }
   const pos=floats(prim.attributes.POSITION),normal=floats(prim.attributes.NORMAL)
   for(let i=0;i<pos.length;i+=3){
     const x=pos[i],y=pos[i+1],sign=Math.sign(x)
     if(Math.abs(y-shoulderY)>.15)continue
     const a=-sign*angle*Math.max(0,Math.min(1,(Math.abs(x)-shoulderX+.065)/.14))
     const rotate=(arr,c,d)=>{
       const u=arr[i]-c,v=arr[i+1]-d
       arr[i]=c+u*Math.cos(a)-v*Math.sin(a)
       arr[i+1]=d+u*Math.sin(a)+v*Math.cos(a)
     }
     rotate(pos,sign*shoulderX,shoulderY);rotate(normal,0,0)
   }
   const acc=g.accessors[prim.attributes.POSITION]
   for(let j=0;j<3;j++){
     const v=pos.filter((_,k)=>k%3===j)
     acc.min[j]=Math.min(...v);acc.max[j]=Math.max(...v)
   }
 }
 const json=Buffer.from(JSON.stringify(g))
 const result=Buffer.concat([b.subarray(0,20),json,Buffer.alloc((4-json.length%4)%4,32),b.subarray(end)])
 result.writeUInt32LE(result.length,8);result.writeUInt32LE(result.length-20-b.length+end,12)
 return result
}
const tilted=[incline(plain,.58,1.406,.2),incline(fs.readFileSync('../characters/char02-no-rig.glb'),.76,1.54,.26)]
for(let j=0;j<2;j++) {
 await p.route('**/angled'+j+'.glb',r=>r.fulfill({body:tilted[j]}))
 await p.route('**/old'+j+'.glb',r=>r.fulfill({path:'../storage/AutoRig-'+(j+1)+'.glb'}))
}

await p.goto('http://127.0.0.1:5173/phase4.html')
await p.evaluate(c=>window.clips=c,clips)
await p.waitForFunction(()=>window.setup!==undefined)
const report=await p.evaluate(()=>setup())
console.log(JSON.stringify(report))
for(let j=0;j<4;j++)fs.writeFileSync('../storage/run/regression4-'+(j+1)+'.glb',Buffer.from(await p.evaluate(j=>files[j],j),'base64'))
const step=Number(process.argv[2]??1)
if(!Number.isInteger(step)||step<1)throw Error('Invalid frame step')
let k=0
for(const [i,m] of clips.entries())for(let f=0;f<m.frame_count;f+=+step){
const s=await p.evaluate(([i,f])=>draw(i,f),[i,f])
fs.writeFileSync(dir+'p4'+step+'-'+String(k++).padStart(3,'0')+'.jpg',Buffer.from(s,'base64'))
}
}finally{await browser.close()}
