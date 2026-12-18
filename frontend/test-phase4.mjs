import {chromium} from 'playwright-core'
import fs from 'node:fs'
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
 const page=await browser.newPage()
 await page.goto('http://127.0.0.1:5173/phase4.html')
 const m=JSON.parse(fs.readFileSync('../storage/run/four1.json'))
 m.available_channels={body:true,facial:true}
 m.body_rotations.forEach((row,i)=>{
  const w=.5-.5*Math.cos(i*Math.PI/30)
  m.facial_weights[i]=m.face_channels.map(c=>/jawOpen|mouthSmile|browOuterUp|eyeBlink/.test(c)?w:0)
  row.forEach((v,k)=>{if(/_(thumb|index|middle|ring|pinky)_/.test(m.canonical_joints[k]))v[0]=w*.35})
 })
 for(let i=1;i<=4;i++){
  const path='../storage/AutoRig4-'+i
  await page.route('**/rig'+i+'.glb',r=>r.fulfill({path:path+'.glb'}))
  const dl=page.waitForEvent('download',{timeout:10000})
  const n=await page.evaluate(async ([i,m])=>(await import('/src/exportMotion.ts')).exportMotion('/rig'+i+'.glb',m,'glb',''),[i,m])
  await (await dl).saveAs(path+'-animated.glb')
  console.log(i,n)
 }
}finally{await browser.close()}
