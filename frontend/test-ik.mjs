import {chromium} from 'playwright-core'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const b=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
try{
 const p=await b.newPage({viewport:{width:1440,height:940}})
 p.setDefaultTimeout(14000)
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.route('**/actor.glb',r=>r.fulfill({path:'../characters/ch01.glb'}))
 await p.goto('http://127.0.0.1:5173/?gen3studio')
 const report=await p.evaluate(async m=>{
  const {prepareIK}=await import('/src/ik.ts')
  const {mapBones,defaults}=await import('/src/rig.ts')
  const {GLTFLoader}=await import('/node_modules/three/examples/jsm/loaders/GLTFLoader.js')
  const {scene}=await new GLTFLoader().loadAsync('/actor.glb')
  const joints=mapBones(scene,m.canonical_joints)
  const results=[]
  for(const [idx,label] of [[9,"upperarm_twist_01_l"],[30,"lowerarm_twist_01_r"],[47,"thigh_twist_01_l"],[52,"calf_twist_01_r"]]){
    const parent=joints[idx],tip=joints[idx+1]
    const b=new parent.constructor()
    b.name=label
    b.position.copy(tip.position).multiplyScalar(.5)
    parent.add(b)
    if(idx===30){b.add(tip);tip.position.multiplyScalar(.5)}
  }
  const base=prepareIK(scene,m,{...defaults,twist:false})
  const test=prepareIK(scene,m,defaults)
  for(const f of [0,5,10,35,75,60,119,35]){
   base.apply(f)
   const pos=b=>b.getWorldPosition(b.position.clone())
   const ref=[11,31,49,53].map(i=>pos(joints[i]))
   test.apply(f)
   const moved=test.extras.map(b=>b.quaternion.angleTo(b.quaternion.clone().identity()))
   const errors=[11,31,49,53].map((i,j)=>pos(joints[i]).distanceTo(ref[j]))
   results.push({moved,maxError:Math.max(...errors)})
  }
  const reach=prepareIK(scene,m,{...defaults,pins:{[m.id+":left"]:{point:[100,100,100],start:0,end:119,weight:1}}})
  reach.apply(30)
  const a=reach.arms[0]
  const dist=a.a.getWorldPosition(a.a.position.clone()).distanceTo(a.c.getWorldPosition(a.c.position.clone()))
  return {results,reach:dist/a.len}
 },JSON.parse(fs.readFileSync('../storage/run/four0.json')))
 console.log(JSON.stringify(report))
 assert(report.results.every(x=>x.moved.length===4&&x.maxError<.00001))
 assert(report.results[0].moved.every((_,j)=>report.results.some(x=>x.moved[j]>.001)))
 assert(report.reach<=1.00001)
 await p.getByRole('button',{name:'Rig Manager'}).click()
 await p.locator('#compare-rig').selectOption("before")
 await p.getByText('Pin right hand',{exact:true}).click()
 await p.getByText('Release right hand',{exact:true}).waitFor()
 await p.waitForTimeout(500)
 await p.screenshot({path:'../storage/run/ik-ui.png'})
 await p.getByText('Save profile',{exact:true}).click()
 await p.reload()
 await p.getByRole('button',{name:'Rig Manager'}).click()
 await p.getByText('Release right hand',{exact:true}).waitFor()
 assert.deepEqual(errors,[])
 console.log('IK UI, saved pin and comparison passed')
}finally{await b.close()}
