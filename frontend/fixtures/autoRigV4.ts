import {Matrix4,Quaternion,Vector3 as V,Box3} from "three"

function middle(values:number[],fallback:number){
 values.sort((a,b)=>a-b)
 return values.length?values[Math.floor(values.length/2)]:fallback
}

// Fit in height units. The lateral samples isolate the arms from the head and torso.
function fit(points:V[]){
 const box=new Box3().setFromPoints(points),h=box.max.y-box.min.y
 const origin=box.getCenter(new V())
 origin.y=box.min.y
 if(!(h>0))throw Error("Empty mesh")
 const p=points.map(v=>v.clone().sub(origin).divideScalar(h))
 const width=(box.max.x-box.min.x)/h/2
 const shoulder=Math.min(.12,width*.32)
 // Fit a line through median cross-sections instead of assuming horizontal arms.
 const samples=Array.from({length:10},(_,i)=>{
   const x=(.54+i*.045)*width
   const slice=p.filter(v=>Math.abs(Math.abs(v.x)-x)<width*.035&&v.y>.25&&v.y<.92)
   return {x,y:middle(slice.map(v=>v.y),NaN)}
 }).filter(v=>Number.isFinite(v.y))
 const slopes=samples.flatMap((v,i)=>samples.slice(i+3).map(u=>(v.y-u.y)/(v.x-u.x)))
 let slope=middle(slopes,0)
 if(Math.abs(slope)<.09)slope=0
 const sy=middle(samples.map(v=>v.y-slope*(v.x-shoulder)),NaN)
 const heightAt=(x:number)=>sy+slope*(x-shoulder)
 const arm=p.filter(v=>Math.abs(v.x)>width*.65&&Math.abs(v.y-heightAt(Math.abs(v.x)))<.08)
 if(width<.24||width>.68||!(sy>.52&&sy<.89&&heightAt(width)>.22&&heightAt(width)<1.02)||arm.length<12)
   throw Error("Use a Y-up humanoid facing +Z with separated, extended arms.")
 const feet=p.filter(v=>v.y<.09)
 const legX=middle(feet.map(v=>Math.abs(v.x)),.07)
 const center=p.filter(v=>Math.abs(v.x)<.008&&v.y>.15&&v.y<sy)
 const crotch=center.reduce((lo,v)=>Math.min(lo,v.y),sy)
 const hip=Math.max(.31,Math.min(sy*.67,crotch+.065))
 const z=middle(p.filter(v=>v.y>.1&&v.y<hip&&Math.abs(v.x)<.16).map(v=>v.z),0)
 const az=middle(arm.map(v=>v.z),z)

 const bones:{name:string,parent:number,a:V,b:V}[]=[]
 function add(name:string,parent:number,a:V,b:V){
   return bones.push({name:"mixamorig"+name,parent,a,b})-1
 }
 const axis=(y:number)=>new V(0,y,z)
 const dy=(sy-hip)/4
 const neck=sy+Math.min(.055,(1-sy)*.25)
 const levels=[hip,hip+dy,hip+2*dy,hip+3*dy,neck,neck+.045,1]
 ;["Hips","Spine","Spine1","Spine2","Neck","Head"].forEach((n,i)=>add(n,i-1,axis(levels[i]),axis(levels[i+1])))
 for(const sign of [1,-1]){
   const side=sign===1?"Left":"Right"
   const chain=(parent:number,names:string[],path:V[])=>{
     names.forEach((name,i)=>{parent=add(side+name,parent,path[i],path[i+1])})
   }
   const pt=(x:number,y:number,d=z)=>new V(sign*x,y,d)
   chain(3,["Shoulder","Arm","ForeArm","Hand"],[
     pt(.035,sy-.018),pt(shoulder,sy,az),pt(width*.59,heightAt(width*.59),az-.006),
     pt(width*.8,heightAt(width*.8),az),pt(width*.895,heightAt(width*.895),az)])
   const ankle=hip*.105
   chain(0,["UpLeg","Leg","Foot","ToeBase"],[
     pt(Math.min(.074,legX*.83),hip),pt(legX*.92,hip*.53,z+.012),pt(legX,ankle),
     pt(legX,.018,z+.067),pt(legX,.01,z+.115)])
 }
 // Five palm lanes per hand, fitted in the arm plane. Estimate each tip
 // separately so short fingers do not inherit the middle finger length.
 for(const sign of [1,-1]){
   const side=sign===1?"Left":"Right"
   const palm=bones.findIndex(b=>b.name==="mixamorig"+side+"Hand")
   const hand=arm.filter(v=>sign*v.x>width*.81)
   const depth=hand.map(v=>v.z).sort((a,b)=>a-b)
   const low=depth[Math.floor(depth.length*.03)]??az-.03
   const high=depth[Math.floor(depth.length*.97)]??az+.03
   const span=Math.max(.025,high-low)
   for(const [k,finger] of ["Thumb","Index","Middle","Ring","Pinky"].entries()){
     const lane=low+span*[.97,.75,.53,.31,.095][k]
     const start=width*(k===0?.81:.894)
     const strip=hand.filter(v=>Math.abs(v.z-lane)<span*.13&&sign*v.x>start)
     const end=strip.reduce((x,v)=>Math.max(x,sign*v.x),start+.035*width)
     const path=[0,.44,.76,1].map(t=>{
       const x=start+(end-start)*t
       const local=strip.filter(v=>Math.abs(sign*v.x-x)<.012)
       return new V(sign*x,heightAt(x)+middle(local.map(v=>v.y-heightAt(sign*v.x)),0),lane-(k===0?(1-t)*span*.34:0))
     })
     let parent=palm
     for(let j=0;j<3;j++)parent=add(side+"Hand"+finger+(j+1),parent,path[j],path[j+1])
   }
 }
 const faceStart=bones.length
 const size=1-neck
 const front=p.filter(v=>v.y>neck&&v.y<neck+size*.7&&Math.abs(v.x)<size*.32).map(v=>v.z).sort((a,b)=>a-b)
 const surface=front[Math.floor(front.length*.94)]??z+size*.4
 const regions:{id:number,c:V,r:V,gain:number}[]=[]
 function region(name:string,x:number,y:number,rx:number,ry:number,gain:number){
   const c=new V(x*size,neck+y*size,surface-.08*size)
   const id=add("Face"+name,5,c.clone().add(new V(0,0,-size*.24)),c)
   regions.push({id,c,r:new V(rx,ry,.23).multiplyScalar(size),gain})
 }
 region("Jaw",0,.14,.29,.135,4)
 for(const sign of [1,-1]){
   const side=sign===1?"Left":"Right"
   region("Mouth"+side,sign*.105,.255,.09,.062,3)
   region("Eyelid"+side,sign*.15,.465,.104,.052,3)
   region("Brow"+side,sign*.15,.56,.14,.055,3)
 }
 // Blend nearby bone segments, keeping opposite legs separate below the pelvis.
 function weights(vertices:V[]){
   // Thin, independent eye-level primitives (frames, lenses and eyeballs)
   // should follow the skull, not stretch with lid and eyebrow controls.
   const bounds=new Box3().setFromPoints(vertices)
   const level=(bounds.getCenter(new V()).y-origin.y)/h
   const rigid=level>neck+.28*size&&level<neck+.68*size&&bounds.max.y-bounds.min.y<h*size*.31
   const indices=new Uint16Array(vertices.length*4),weights=new Float32Array(indices.length)
   const segments=bones.slice(0,faceStart).map(({a,b},id)=>({id,a,d:b.clone().sub(a),score:0}))
   const v=new V(),offset=new V()
   vertices.forEach((point,i)=>{
     if(rigid){indices[i*4]=5;weights[i*4]=1;return}
     v.copy(point).sub(origin).divideScalar(h)
     const reach=Math.abs(v.x)/width
     if(v.y>neck+.015&&Math.abs(v.x)<size*.56&&!(reach>.54&&Math.abs(v.y-heightAt(Math.abs(v.x)))<.08)){
       const ranked=regions.map(({id,c,r,gain})=>({id,score:gain*Math.exp(-offset.copy(v).sub(c).divide(r).lengthSq())}))
       ranked.push({id:5,score:1})
       ranked.sort((a,b)=>b.score-a.score)
       const sum=ranked.slice(0,4).reduce((n,r)=>n+r.score,0)
       for(let j=0;j<4;j++){indices[i*4+j]=ranked[j].id;weights[i*4+j]=ranked[j].score/sum}
       return
     }
     const inHand=reach>.78&&Math.abs(v.y-heightAt(Math.abs(v.x)))<.085
     for(const s of segments){
       if(s.id>=22&&!inHand){s.score=0;continue}
       const {id,a,d}=s
       offset.copy(v).sub(a)
       const t=Math.max(0,Math.min(1,offset.dot(d)/d.lengthSq()))
       const distance=offset.addScaledVector(d,-t).lengthSq()
       const opposite=a.x*v.x<0&&v.y<hip&&Math.abs(v.x)>.01
       const head=v.y>neck+.028&&reach<.49
       s.score=(head&&id!==5||opposite)?0:1/((inHand?.000035:.00068)+distance)**3
     }
     segments.sort((a,b)=>b.score-a.score)
     const sum=segments[0].score+segments[1].score+segments[2].score+segments[3].score
     for(let k=0;k<4;k++){
       indices[4*i+k]=segments[k].id
       weights[4*i+k]=segments[k].score/sum
     }
   })
   return {indices,weights}
 }
 return {bones:bones.map(b=>({...b,a:b.a.clone().multiplyScalar(h).add(origin)})),weights}
}

// Append skin attributes and inverse bind matrices without re-encoding textures or morphs.
export function autoRig(data:ArrayBuffer){
 const view=new DataView(data),word=(i:number)=>view.getUint32(i,true)
 if(word(0)!==0x46546c67||word(4)!==2)throw Error("Expected GLB 2.0")
 const end=20+word(12)
 const g=JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,end-20)))
 if(g.nodes?.some((n:any)=>n.skin!=null))return data
 if(!g.meshes?.length||word(end+4)!==0x004e4942)throw Error("Embedded GLB mesh required")
 const bin=new Uint8Array(data,end+8,word(end))
 const chunks=[bin]
 let size=bin.length
 function append(values:Float32Array|Uint16Array,type:string,count:number){
   const bufferView=g.bufferViews.push({buffer:0,byteOffset:size,byteLength:values.byteLength})-1
   chunks.push(new Uint8Array(values.buffer as ArrayBuffer))
   size+=values.byteLength
   return g.accessors.push({bufferView,type,count,componentType:values instanceof Float32Array?5126:5123})-1
 }
 const scene=g.scenes[g.scene??0],seen=new Set<number>(),points:V[]=[]
 const parts:{prim:any,vertices:V[],matrix:Matrix4,node:any}[]=[]
 function visit(i:number,parent:Matrix4){
   if(seen.has(i))throw Error("Invalid node hierarchy")
   seen.add(i)
   const n=g.nodes[i]
   const local=n.matrix?new Matrix4().fromArray(n.matrix):new Matrix4().compose(
     new V().fromArray(n.translation??[0,0,0]),new Quaternion().fromArray(n.rotation??[0,0,0,1]),new V().fromArray(n.scale??[1,1,1]))
   const matrix=parent.clone().multiply(local)
   if(n.mesh!=null){
     const mesh=g.nodes.some((other:any)=>other!==n&&other.mesh===n.mesh)
       ? structuredClone(g.meshes[n.mesh]):g.meshes[n.mesh]
     if(mesh!==g.meshes[n.mesh])n.mesh=g.meshes.push(mesh)-1
     for(const prim of mesh.primitives){
       const a=g.accessors[prim.attributes.POSITION],b=g.bufferViews[a.bufferView]
       if(!b||b.buffer||a.sparse||a.componentType!==5126||prim.extensions?.KHR_draco_mesh_compression||b.extensions?.EXT_meshopt_compression)
         throw Error("Export an uncompressed float-position GLB for auto-rigging")
       const vertices:V[]=[]
       if(points.length+a.count>1500000)throw Error("Simplify to under 1.5M vertices for auto-rigging")
       for(let j=0;j<a.count;j++){
         const off=(b.byteOffset??0)+(a.byteOffset??0)+j*(b.byteStride??12)
         const v=new V().fromArray(new Float32Array(data,end+8+off,3)).applyMatrix4(matrix)
         vertices.push(v);points.push(v)
       }
       parts.push({prim,vertices,matrix,node:n})
     }
   }
   for(const child of n.children??[])visit(child,matrix)
 }
 for(const i of scene.nodes)visit(i,new Matrix4())
 const {bones,weights}=fit(points)
 const joints=bones.map(({name,parent,a})=>{
   const translation=a.clone().sub(bones[parent]?.a??new V()).toArray()
   return g.nodes.push({name,translation})-1
 })
 bones.forEach(({parent},i)=>{
   if(parent<0)scene.nodes.push(joints[i])
   else (g.nodes[joints[parent]].children??=[]).push(joints[i])
 })
 g.skins??=[]
 for(const {prim,vertices,matrix,node} of parts){
   if(node.skin==null){
     const ibm=new Float32Array(bones.flatMap(({a})=>new Matrix4().makeTranslation(-a.x,-a.y,-a.z).multiply(matrix).toArray()))
     node.skin=g.skins.push({joints,skeleton:joints[0],inverseBindMatrices:append(ibm,"MAT4",bones.length)})-1
   }
   const w=weights(vertices)
   // One diffusion pass over actual triangle edges. Never bridge disconnected
   // fingers or clothing by searching for nearby vertices in world space.
   if((prim.mode??4)===4){
     const idx=g.accessors[prim.indices],bv=idx&&g.bufferViews[idx.bufferView]
     const count=idx?.count??vertices.length
     const bytes=idx?({5121:1,5123:2,5125:4} as Record<number,number>)[idx.componentType]:0
     if(idx&&(!bytes||!bv||bv.buffer||idx.sparse))throw Error("Unsupported triangle indices")
     const neighbors=new Map<number,Set<number>>()
     function corner(i:number){
       if(!idx)return i
       const at=end+8+(bv.byteOffset??0)+(idx.byteOffset??0)+i*bytes
       const x=bytes===1?view.getUint8(at):bytes===2?view.getUint16(at,true):word(at)
       if(x>=vertices.length)throw Error("Invalid triangle")
       return x
     }
     for(let i=0;i+2<count;i+=3){
       const ids=[corner(i),corner(i+1),corner(i+2)]
       for(const id of ids){
         let row=neighbors.get(id)
         if(!row)neighbors.set(id,row=new Set())
         for(const j of ids)if(id!==j)row.add(j)
       }
     }
     const before=w.weights.slice(),joint=w.indices.slice()
     neighbors.forEach((row,id)=>{
       if(!row.size)return
       const scores=new Map<number,number>()
       function blend(j:number,f:number){
         for(let k=4*j;k<4*j+4;k++)scores.set(joint[k],(scores.get(joint[k])??0)+before[k]*f)
       }
       blend(id,.8)
       row.forEach(j=>blend(j,.2/row.size))
       const best=[...scores].sort((a,b)=>b[1]-a[1]).slice(0,4)
       const sum=best.reduce((n,x)=>n+x[1],0)
       for(let j=0;j<4;j++){
         w.indices[4*id+j]=best[j]?.[0]??0
         w.weights[4*id+j]=(best[j]?.[1]??0)/sum
       }
     })
   }
   prim.attributes.JOINTS_0=append(w.indices,"VEC4",vertices.length)
   prim.attributes.WEIGHTS_0=append(w.weights,"VEC4",vertices.length)
 }
 g.buffers[0].byteLength=size
 const json=new TextEncoder().encode(JSON.stringify(g)),len=Math.ceil(json.length/4)*4
 const output=new Uint8Array(28+len+size)

 new Uint32Array(output.buffer,0,5).set([word(0),2,output.length,len,0x4e4f534a])
 output.fill(32,20,20+len);output.set(json,20)
 new Uint32Array(output.buffer,20+len,2).set([size,0x004e4942])
 let offset=28+len
 for(const chunk of chunks){output.set(chunk,offset);offset+=chunk.length}
 return output.buffer
}
