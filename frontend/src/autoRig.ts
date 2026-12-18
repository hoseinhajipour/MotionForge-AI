import {digits,traceSurface} from "./surfaceRig"
import {Euler,Matrix4,Quaternion,Vector3 as V,Box3} from "three"

const BAKED_FACE_CHANNELS=["jawOpen","mouthSmileLeft","mouthSmileRight","mouthFrownLeft","mouthFrownRight","eyeBlinkLeft","eyeBlinkRight","eyeSquintLeft","eyeSquintRight","browDownLeft","browDownRight","browInnerUp","mouthFunnel","mouthPucker","mouthClose","eyeWideLeft","eyeWideRight"]

function middle(values:number[],fallback:number){
 values.sort((a,b)=>a-b)
 return values.length?values[Math.floor(values.length/2)]:fallback
}

function bakedFaceDeltas(vertices:V[],indices:Uint16Array,weights:Float32Array,bones:{name:string;parent:number;a:V;b:V}[],meshMatrix:Matrix4,channel:string,height:number){
 const worlds:Matrix4[]=[]
 for(const [i,bone] of bones.entries()){
   const offset=new V(),rotation=new Euler()
   const side=bone.name.endsWith("Left")?1:-1
   if(channel==="jawOpen"&&bone.name.endsWith("FaceJaw"))rotation.x=.78
   if(channel==="jawOpen"&&bone.name.endsWith("FaceUpperLip"))offset.y=height*.016
   if(channel==="jawOpen"&&bone.name.endsWith("FaceLowerLip"))offset.y=-height*.052
   if(channel==="jawOpen"&&/FaceMouth(Left|Right)$/.test(bone.name))offset.y=-height*.014
   if(channel==="mouthSmileLeft"&&bone.name.endsWith("FaceMouthLeft")){rotation.z=-.5;offset.y=height*.03}
   if(channel==="mouthSmileRight"&&bone.name.endsWith("FaceMouthRight")){rotation.z=.5;offset.y=height*.03}
   if(channel==="mouthFrownLeft"&&bone.name.endsWith("FaceMouthLeft")){rotation.z=.46;offset.y=-height*.03}
   if(channel==="mouthFrownRight"&&bone.name.endsWith("FaceMouthRight")){rotation.z=-.46;offset.y=-height*.03}
   if(channel==="eyeBlinkLeft"&&bone.name.endsWith("FaceEyelidLeft"))offset.y=-height*.038
   if(channel==="eyeBlinkRight"&&bone.name.endsWith("FaceEyelidRight"))offset.y=-height*.038
   if(channel==="eyeSquintLeft"&&bone.name.endsWith("FaceEyelidLeft"))offset.y=-height*.019
   if(channel==="eyeSquintRight"&&bone.name.endsWith("FaceEyelidRight"))offset.y=-height*.019
   if(channel==="eyeWideLeft"&&bone.name.endsWith("FaceEyelidLeft"))offset.y=height*.034
   if(channel==="eyeWideRight"&&bone.name.endsWith("FaceEyelidRight"))offset.y=height*.034
   if(channel==="browDownLeft"&&bone.name.endsWith("FaceBrowLeft"))offset.y=-height*.036
   if(channel==="browDownRight"&&bone.name.endsWith("FaceBrowRight"))offset.y=-height*.036
   if(channel==="browInnerUp"&&/FaceBrow(Left|Right)$/.test(bone.name))offset.y=height*.04
   if((channel==="mouthFunnel"||channel==="mouthPucker")&&/FaceMouth(Left|Right)$/.test(bone.name)){
     offset.x=-side*height*(channel==="mouthPucker"?.035:.022);offset.z=height*(channel==="mouthPucker"?.065:.045)
   }
   if(channel==="mouthClose"&&bone.name.endsWith("FaceLowerLip"))offset.y=height*.03
   const localOffset=bone.a.clone().sub(bones[bone.parent]?.a??new V()).add(offset)
   const local=new Matrix4().compose(localOffset,new Quaternion().setFromEuler(rotation),new V(1,1,1))
   worlds[i]=bone.parent<0?local:worlds[bone.parent].clone().multiply(local)
 }
 const inverseMesh=meshMatrix.clone().invert(),skin=worlds.map((world,i)=>world.clone().multiply(new Matrix4().makeTranslation(-bones[i].a.x,-bones[i].a.y,-bones[i].a.z)))
 const deltas=new Float32Array(vertices.length*3),deformed=new V(),local=new V(),original=new V(),temp=new V(),threshold=height*.000015
 vertices.forEach((point,i)=>{
   deformed.set(0,0,0)
   for(let k=0;k<4;k++){
     const weight=weights[i*4+k]
     if(weight>0)deformed.addScaledVector(temp.copy(point).applyMatrix4(skin[indices[i*4+k]]),weight)
   }
   original.copy(point).applyMatrix4(inverseMesh)
   local.copy(deformed).applyMatrix4(inverseMesh).sub(original)
   if(local.lengthSq()<threshold*threshold)return
   deltas[i*3]=local.x;deltas[i*3+1]=local.y;deltas[i*3+2]=local.z
 })
 return deltas
}

// Fit in height units. The lateral samples isolate the arms from the head and torso.
type FaceScan={points:(number[]|null)[];confidence:number};
function fit(points:V[],edges:Map<number,Set<number>>,scan?:FaceScan){
 const box=new Box3().setFromPoints(points),h=box.max.y-box.min.y
 const origin=box.getCenter(new V())
 origin.y=box.min.y
 if(!(h>0))throw Error("Empty mesh")
 const p=points.map(v=>v.clone().sub(origin).divideScalar(h))
 const scanned=(ids:number[])=>{
   if(!scan||scan.confidence<.1)return undefined
   const found=ids.map(id=>scan.points[id]).filter((v):v is number[]=>!!v&&v.length>=3&&v.every(Number.isFinite))
   if(!found.length)return undefined
   return found.reduce((sum,v)=>sum.add(new V().fromArray(v)),new V()).multiplyScalar(1/found.length).sub(origin).divideScalar(h)
 }
 const eyeAnchors=[scanned([33,133,159,145]),scanned([362,263,386,374])].filter((v):v is V=>!!v).sort((a,b)=>b.x-a.x)
 const mouthAnchors=[scanned([61]),scanned([291])].filter((v):v is V=>!!v).sort((a,b)=>b.x-a.x)
 const browAnchors=[scanned([70,63,105,66,107]),scanned([300,293,334,296,336])].filter((v):v is V=>!!v).sort((a,b)=>b.x-a.x)
 const upperLipAnchor=scanned([13,12,0]),lowerLipAnchor=scanned([14,15,17])
 const chinAnchor=scanned([152])
 const surfaceFit=traceSurface(p,edges)
 const {left,right,eye}=surfaceFit
 const traced=left&&right
 const lookup=new Map(points.map((v,i)=>[v,i]))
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
 const sy=traced?(left.shoulder.y+right.shoulder.y)/2:middle(samples.map(v=>v.y-slope*(v.x-shoulder)),NaN)
 const heightAt=(x:number)=>sy+slope*(x-shoulder)
 const arm=p.filter(v=>Math.abs(v.x)>width*.65&&Math.abs(v.y-heightAt(Math.abs(v.x)))<.08)
 if(!traced&&(width<.24||width>.68||!(sy>.52&&sy<.89&&heightAt(width)>.22&&heightAt(width)<1.02)||arm.length<12))
   throw Error("Use a Y-up humanoid facing +Z with distinct limbs and connected arm geometry.")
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
   const limb=sign===1?left:right
   chain(3,["Shoulder","Arm","ForeArm","Hand"],traced&&limb?[pt(.035,sy-.018),limb.shoulder,limb.elbow,limb.wrist,limb.palm]:[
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
   const limb=sign===1?left:right
   const hand=traced&&limb?limb.hand:arm.filter(v=>sign*v.x>width*.79)
   const paths=digits(bones[palm].a,bones[palm].b,hand)
   for(const [k,finger] of ["Thumb","Index","Middle","Ring","Pinky"].entries()){
     const path=paths[k]
     let parent=palm
     for(let j=0;j<3;j++)parent=add(side+"Hand"+finger+(j+1),parent,path[j],path[j+1])
   }
 }
 const faceStart=bones.length
 const size=1-neck
 const front=p.filter(v=>v.y>neck&&v.y<neck+size*.7&&Math.abs(v.x)<size*.32).map(v=>v.z).sort((a,b)=>a-b)
 const surface=front[Math.floor(front.length*.94)]??z+size*.4
 const regions:{id:number,c:V,r:V,gain:number}[]=[]
 function region(name:string,x:number,y:number,rx:number,ry:number,gain:number,anchor?:V){
   const offset=eye?Math.max(-size*.125,Math.min(size*.125,eye.y-neck-size*.465)):0
   const px=anchor?.x??(eye?x*Math.max(size*.7,Math.min(size*1.3,eye.x/.15)):x*size)
   const py=anchor?.y??(neck+y*size+offset*Math.min(1,y/.465))
   const local=p.filter(v=>Math.abs(v.y-py)<size*.055&&Math.abs(v.x-px)<size*.11).map(v=>v.z).sort((a,b)=>a-b)
   const c=anchor?.clone()??new V(px,py,local[Math.floor(local.length*.87)]??surface)
   c.z-=.025*size
   const id=add("Face"+name,5,c.clone().add(new V(0,0,-size*.155)),c)
   regions.push({id,c,r:new V(rx,ry,.23).multiplyScalar(size),gain})
 }
 const mouthCenter=mouthAnchors.length===2?mouthAnchors[0].clone().add(mouthAnchors[1]).multiplyScalar(.5):undefined
 const jawAnchor=chinAnchor&&mouthCenter?chinAnchor.clone().lerp(mouthCenter,.42):chinAnchor
 region("Jaw",0,.14,.29,.16,4,jawAnchor)
 for(const sign of [1,-1]){
   const side=sign===1?"Left":"Right"
   const i=sign===1?0:1
   region("Mouth"+side,sign*.105,.255,.09,.062,3,mouthAnchors[i])
   region("Eyelid"+side,sign*.15,.465,.104,.052,3,eyeAnchors[i])
   region("Brow"+side,sign*.15,.56,.14,.055,3,browAnchors[i])
 }
 region("UpperLip",0,.255,.17,.047,2.4,upperLipAnchor)
 region("LowerLip",0,.235,.17,.052,2.4,lowerLipAnchor)
 for(const [i,side] of ["Left","Right"].entries()){
   const center=eyeAnchors[i]?.clone()??surfaceFit.eyeCenters[i]?.clone()??new V((i===0?1:-1)*size*.15,neck+size*.465,surface+size*.07)
   add("Eye"+side,5,center.clone().add(new V(0,0,-size*.025)),center)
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
     const index=lookup.get(point)!
     const eyeIndex=surfaceFit.eyeGroups.findIndex(([,group])=>group.has(index))
     if(eyeIndex>=0){
       const joint=bones.findIndex(b=>b.name==="mixamorigFaceEye"+(surfaceFit.eyeGroups[eyeIndex][0]>0?"Left":"Right"))
       if(joint>=0){indices[i*4]=joint;weights[i*4]=1;return}
     }
     if(rigid||surfaceFit.isolated.has(index)){indices[i*4]=5;weights[i*4]=1;return}
     v.copy(point).sub(origin).divideScalar(h)
     const limb=traced&&(left.members.has(index)?left:right.members.has(index)?right:null)
     const distal=limb?limb.fromTip[index]:Infinity
     const reach=Math.abs(v.x)/width
     if(!limb&&v.y>neck+.015&&Math.abs(v.x)<size*.56&&!(reach>.54&&Math.abs(v.y-heightAt(Math.abs(v.x)))<.08)){
       const ranked=regions.map(({id,c,r,gain})=>({id,score:gain*Math.exp(-offset.copy(v).sub(c).divide(r).lengthSq())}))
       ranked.push({id:5,score:1})
       ranked.sort((a,b)=>b.score-a.score)
       const sum=ranked.slice(0,4).reduce((n,r)=>n+r.score,0)
       for(let j=0;j<4;j++){indices[i*4+j]=ranked[j].id;weights[i*4+j]=ranked[j].score/sum}
       return
     }
     const inHand=traced?limb&&(distal<.166||surfaceFit.dist[index]>limb.max-.138):reach>.78&&Math.abs(v.y-heightAt(Math.abs(v.x)))<.085
     for(const s of segments){
       if(s.id>=22&&!inHand){s.score=0;continue}
       const {id,a,d}=s
       if(traced){
         const isArm=(id>=7&&id<=9)||(id>=15&&id<=17)||id>=22
         if((distal<.26&&!isArm)||(!limb&&isArm)||(distal>.33&&isArm&&id!==7&&id!==15)||(limb&&isArm&&a.x*limb.shoulder.x<0)){
           s.score=0;continue
         }
       }
       offset.copy(v).sub(a)
       const t=Math.max(0,Math.min(1,offset.dot(d)/d.lengthSq()))
       const distance=offset.addScaledVector(d,-t).lengthSq()
       const opposite=a.x*v.x<0&&v.y<hip&&Math.abs(v.x)>.01
       const head=!limb&&v.y>neck+.028&&reach<.49
       s.score=(head&&id!==5||opposite)?0:1/((inHand?.000035:.00068)+distance)**3
     }
     segments.sort((a,b)=>b.score-a.score)
     const sum=segments[0].score+segments[1].score+segments[2].score+segments[3].score
     if(!Number.isFinite(sum)||sum<=0)throw Error("Unusable weights. Check the mesh for invalid or overlapping limbs.")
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
export function autoRig(data:ArrayBuffer,scan?:FaceScan){
 const view=new DataView(data),word=(i:number)=>view.getUint32(i,true)
 if(word(0)!==0x46546c67||word(4)!==2)throw Error("Expected GLB 2.0")
 const end=20+word(12)
 const g=JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,end-20)))
 if(g.nodes?.some((n:any)=>n.skin!=null))return data
 if(!g.meshes?.length||word(end+4)!==0x004e4942)throw Error("Embedded GLB mesh required")
 const bin=new Uint8Array(data,end+8,word(end))
 const chunks=[bin]
 let size=bin.length
 function appendBufferView(values:Float32Array|Uint16Array|Uint32Array){
   const padding=(4-size%4)%4
   if(padding){chunks.push(new Uint8Array(padding));size+=padding}
   const bufferView=g.bufferViews.push({buffer:0,byteOffset:size,byteLength:values.byteLength})-1
   chunks.push(new Uint8Array(values.buffer as ArrayBuffer))
   size+=values.byteLength
   return bufferView
 }
 function append(values:Float32Array|Uint16Array|Uint32Array,type:string,count:number){
   const bufferView=appendBufferView(values)
   const componentType=values instanceof Float32Array?5126:values instanceof Uint32Array?5125:5123
   return g.accessors.push({bufferView,type,count,componentType})-1
 }
 function sparseTarget(values:Float32Array){
   const vertexCount=values.length/3,active:number[]=[]
   for(let i=0;i<vertexCount;i++)if(values[i*3]!==0||values[i*3+1]!==0||values[i*3+2]!==0)active.push(i)
   if(!active.length)return g.accessors.push({type:"VEC3",componentType:5126,count:vertexCount})-1
   const indices=vertexCount>65535?new Uint32Array(active):new Uint16Array(active)
   const indexView=appendBufferView(indices)
   const sparseValues=new Float32Array(active.length*3)
   active.forEach((vertex,i)=>sparseValues.set(values.subarray(vertex*3,vertex*3+3),i*3))
   const valueView=appendBufferView(sparseValues)
   return g.accessors.push({type:"VEC3",componentType:5126,count:vertexCount,sparse:{count:active.length,indices:{bufferView:indexView,componentType:vertexCount>65535?5125:5123},values:{bufferView:valueView}}})-1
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
 const edges=new Map<number,Set<number>>(),starts=new Map<V[],number>()
 let base=0
 for(const {prim,vertices} of parts){
   starts.set(vertices,base)
   if((prim.mode??4)===4){
     const idx=g.accessors[prim.indices],bv=idx&&g.bufferViews[idx.bufferView]
     const count=idx?.count??vertices.length
     const bytes=idx?({5121:1,5123:2,5125:4} as Record<number,number>)[idx.componentType]:0
     if(idx&&(!bytes||!bv||bv.buffer||idx.sparse))throw Error("Unsupported triangle indices")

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
         let row=edges.get(base+id)
         if(!row)edges.set(base+id,row=new Set())
         for(const j of ids)if(id!==j)row.add(base+j)
       }
     }
   }
   base+=vertices.length
 }
 const {bones,weights}=fit(points,edges,scan)
 const rigHeight=new Box3().setFromPoints(points).getSize(new V()).y
 const joints=bones.map(({name,parent,a})=>{
   const translation=a.clone().sub(bones[parent]?.a??new V()).toArray()
   return g.nodes.push({name,translation})-1
 })
 bones.forEach(({parent},i)=>{
   if(parent<0)scene.nodes.push(joints[i])
   else (g.nodes[joints[parent]].children??=[]).push(joints[i])
 })
 g.skins??=[]
 const morphMeshes=new Map<number,{oldCount:number}>()
 for(const {prim,vertices,matrix,node} of parts){
   if(node.skin==null){
     const ibm=new Float32Array(bones.flatMap(({a})=>new Matrix4().makeTranslation(-a.x,-a.y,-a.z).multiply(matrix).toArray()))
     node.skin=g.skins.push({joints,skeleton:joints[0],inverseBindMatrices:append(ibm,"MAT4",bones.length)})-1
   }
   const w=weights(vertices)
   // One diffusion pass over actual triangle edges. Never bridge disconnected
   // fingers or clothing by searching for nearby vertices in world space.
   if((prim.mode??4)===4){
     const neighbors=new Map<number,Set<number>>()
     const base=starts.get(vertices)!
     for(let i=0;i<vertices.length;i++){
       const row=edges.get(base+i)
       if(row)neighbors.set(i,new Set([...row].map(j=>j-base).filter(j=>j>=0&&j<vertices.length)))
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
   const meshIndex=node.mesh,mesh=g.meshes[meshIndex]
   let morph=morphMeshes.get(meshIndex)
   if(!morph){
     const oldCount=mesh.weights?.length??Math.max(0,...mesh.primitives.map((part:any)=>part.targets?.length??0))
     const oldNames=Array.isArray(mesh.extras?.targetNames)?mesh.extras.targetNames.slice(0,oldCount):[]
     while(oldNames.length<oldCount)oldNames.push(`Morph_${oldNames.length}`)
     const names=[...oldNames,...BAKED_FACE_CHANNELS.map(channel=>oldNames.some((name:string)=>name.toLowerCase()===channel.toLowerCase())?`MF_Auto_${channel}`:channel)]
     mesh.extras={...(mesh.extras??{}),targetNames:names}
     mesh.weights=[...(mesh.weights??Array(oldCount).fill(0)),...BAKED_FACE_CHANNELS.map(()=>0)]
     for(const other of g.nodes)if(other.mesh===meshIndex&&other.weights)other.weights=[...other.weights,...BAKED_FACE_CHANNELS.map(()=>0)]
     morph={oldCount};morphMeshes.set(meshIndex,morph)
   }
   prim.targets??=[]
   while(prim.targets.length<morph.oldCount)prim.targets.push({})
   for(const channel of BAKED_FACE_CHANNELS){
     const deltas=bakedFaceDeltas(vertices,w.indices,w.weights,bones,matrix,channel,rigHeight)
     prim.targets.push({POSITION:sparseTarget(deltas)})
   }
 }
 const finalPadding=(4-size%4)%4
 if(finalPadding){chunks.push(new Uint8Array(finalPadding));size+=finalPadding}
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
