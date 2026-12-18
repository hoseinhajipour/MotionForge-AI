import {Vector3 as V, Box3} from "three"

type Graph=Map<number,Set<number>>
const mean=(vs:V[])=>vs.reduce((s,v)=>s.add(v),new V()).divideScalar(vs.length||1)
const clamp=(x:number,min:number,max:number)=>Math.max(min,Math.min(max,x))

// Multi-source shortest paths on welded triangle edges. Coincident UV seam
// vertices communicate without adding shortcuts across a narrow armpit.
export function traceSurface(p:V[],edges:Graph){
 const welded=new Map<string,number>()
 let dist=new Float64Array(p.length).fill(Infinity)
 const queue:[number,number][]=[]
 function push(i:number,d:number){
   if(d>=dist[i])return
   dist[i]=d
   let j=queue.length
   while(j&&queue[(j-1)>>1][0]>d){queue[j]=queue[(j-1)>>1];j=(j-1)>>1}
   queue[j]=[d,i]
 }
 p.forEach((v,i)=>{
   const key=[v.x,v.y,v.z].map(x=>Math.round(x*1e5)).join("/")
   const j=welded.get(key)
   if(j===undefined)welded.set(key,i)
   else {edges.get(i)?.add(j);edges.get(j)?.add(i)}
   if(Math.abs(v.x)<.055)push(i,0)
 })
 function drain(){while(queue.length){
   const [d,i]=queue[0],last=queue.pop()!
   if(queue.length){
     let k=0
     while(k*2+1<queue.length){
       let j=k*2+1
       if(queue[j+1]?.[0]<queue[j][0])j++
       if(queue[j][0]>=last[0])break
       queue[k]=queue[j];k=j
     }
     queue[k]=last
   }
   if(d!==dist[i])continue
   edges.get(i)?.forEach(j=>push(j,d+p[i].distanceTo(p[j])))
 }
 }
 drain()
 // Isolated paired eye components provide stronger landmarks than head height.
 const seen=new Set<number>(),eyes:V[]=[],isolated=new Set<number>(),eyeGroups:[number,Set<number>][]=[]
 for(const i of edges.keys()){
   if(seen.has(i)||p[i].y<.7)continue
   const group=[i];seen.add(i)
   for(const j of group)edges.get(j)?.forEach(k=>{if(!seen.has(k)){seen.add(k);group.push(k)}})
   if(group.length<6)continue
   const box=new Box3().setFromPoints(group.map(j=>p[j]))
   const c=box.getCenter(new V()),s=box.getSize(new V())
   if(c.y>.78&&c.y<.96&&Math.abs(c.x)<.09&&Math.abs(c.x)>.012&&s.x<.11&&s.y<.09&&s.z<.12){
     eyes.push(c);group.forEach(j=>isolated.add(j));eyeGroups.push([Math.sign(c.x),new Set(group)])
   }
 }
 const pairs=eyes.filter(a=>eyes.some(b=>a.x*b.x<0&&Math.abs(a.y-b.y)<.012&&Math.abs(a.z-b.z)<.025))
 const eye=pairs.length?mean(pairs.map(v=>new V(Math.abs(v.x),v.y,v.z))):null
 function trace(sign:number){
   let tip=-1
   p.forEach((v,i)=>{
     if(sign*v.x>.065&&v.y>.22&&v.y<.89&&dist[i]<.85&&dist[i]>(tip<0?.29:dist[tip]))tip=i
   })
   if(tip<0)return
   const max=dist[tip]
   const torso=dist
   dist=new Float64Array(p.length).fill(Infinity)
   push(tip,0);drain()
   const fromTip=dist
   dist=torso
   const members=new Set([tip])
   for(const i of members)edges.get(i)?.forEach(j=>{
     if(fromTip[j]<.39&&dist[j]>.085&&sign*p[j].x>.035)members.add(j)
   })
   const ids=[...members]
   const ring=(t:number)=>{
     const sample=ids.filter(i=>Math.abs(fromTip[i]-t)<.023)
     return sample.length?mean(sample.map(i=>p[i])):null
   }
   const wrist=ring(.155),elbow=ring(.236),upper=ring(.31),palm=ring(.095)
   if(!wrist||!elbow||!upper||!palm)return
   // Average across all fingers at the same distance from the torso.
   // Walking back from just the longest tip biases the pivot toward one digit.
   const band=ids.filter(i=>Math.abs(max-dist[i]-.112)<.023)
   if(band.length)wrist.lerp(mean(band.map(i=>p[i])),.72)
   const tips=ids.filter(i=>dist[i]>max-.045)
   if(tips.length)palm.copy(wrist).lerp(mean(tips.map(i=>p[i])),.56)
   const axis=upper.clone().sub(elbow).normalize()
   const shoulder=ring(.357)??upper.clone().addScaledVector(axis,.045)
   shoulder.x=sign*clamp(sign*shoulder.x,.09,.158)
   if(shoulder.y<.52||shoulder.y>.88||wrist.distanceTo(elbow)<.066)return
   // Refine bend using two fitted shaft directions and a shared hinge.
   const lower=ring(.19)
   if(lower){
     const u=elbow.clone().sub(upper).normalize(),v=elbow.clone().sub(lower).normalize()
     const c=u.dot(v),delta=lower.clone().sub(upper)
     if(Math.abs(c)<.93){
       const t=clamp((delta.dot(u)-c*delta.dot(v))/(1-c*c),.025,.105)
       const a=upper.clone().addScaledVector(u,t)
       const b=lower.clone().addScaledVector(v,a.clone().sub(lower).dot(v))
       elbow.lerp(a.lerp(b,.5),.65)
     }
   }
   const hand=ids.filter(i=>fromTip[i]<.17||dist[i]>max-.138).map(i=>p[i])
   return {shoulder,elbow,wrist,palm,hand,members,max,fromTip}
 }
 const eyeCenters:[V|null,V|null]=[null,null]
 if(pairs.length){
   for(const c of pairs)eyeCenters[c.x>0?0:1]=c
 }else if(eye){
   eyeCenters[0]=new V(eye.x,eye.y,eye.z);eyeCenters[1]=new V(-eye.x,eye.y,eye.z)
 }
 return {left:trace(1),right:trace(-1),dist,eye,eyeCenters,eyeGroups,isolated}
}

// Infer palm width in the plane normal to the hand, then fit each digit
// against the samples in its own local frame.
export function digits(wrist:V,palm:V,hand:V[]){
 const along=palm.clone().sub(wrist).normalize()
 const transverse=hand.map(v=>v.clone().sub(palm)).map(v=>v.addScaledVector(along,-v.dot(along)))
 const lateral=new V(0,0,1)
 if(Math.abs(along.z)>.94)lateral.set(0,1,0)
 for(let n=0;n<10;n++){
   const sum=new V()
   for(const v of transverse)sum.addScaledVector(v,v.dot(lateral))
   if(sum.lengthSq()>1e-14)lateral.copy(sum.normalize())
 }
 if(lateral.z<0)lateral.negate()
 const normal=along.clone().cross(lateral).normalize()
 const samples=hand.map(v=>{
   const d=v.clone().sub(wrist)
   return {x:d.dot(along),y:d.dot(normal),z:d.dot(lateral)}
 })
 const sorted=samples.map(v=>v.z).sort((a,b)=>a-b)
 const low=sorted[Math.floor(sorted.length*.025)]??-.03
 const span=clamp((sorted[Math.floor(sorted.length*.975)]??.03)-low,.026,.13)
 const length=clamp(samples.reduce((m,v)=>Math.max(m,v.x),.05),.06,.16)
 return [.96,.74,.53,.31,.1].map((fraction,k)=>{
   const lane=low+span*fraction
   const start=length*(k===0?.12:.45)
   const strip=samples.filter(v=>Math.abs(v.z-lane)<span*.135&&v.x>start)
   const end=clamp(strip.reduce((x,v)=>Math.max(x,v.x),start+.02),start+.018,length)
   return [0,.45,.76,1].map(t=>{
     const x=start+(end-start)*t
     const near=strip.filter(v=>Math.abs(v.x-x)<.014)
     const depth=near.reduce((s,v)=>s+v.y,0)/(near.length||1)
     const offset=near.reduce((s,v)=>s+v.z-lane,0)/(near.length||1)
     return wrist.clone().addScaledVector(along,x).addScaledVector(normal,depth*.75)
       .addScaledVector(lateral,lane+offset*.65-(k===0?(1-t)*span*.34:0))
   })
 })
}

