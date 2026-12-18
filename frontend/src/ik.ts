import * as T from "three";
import {defaults,mapBones,retarget,type Profile} from "./rig";
import type {Motion} from "./App";
import canonical from "./bind.json";

const V=T.Vector3,Q=T.Quaternion;
const pos=(b:T.Object3D)=>b.getWorldPosition(new V());
const rot=(b:T.Object3D)=>b.getWorldQuaternion(new Q());
const clamp=T.MathUtils.clamp;
const smooth=(t:number)=>T.MathUtils.smoothstep(t,0,1);
type Chain={a:T.Bone,b:T.Bone,c:T.Bone,len:number,side:string,arm:boolean};
type Goal={point:T.Vector3,weight:number,flat:boolean};
const ref:Record<string,number[]>=canonical.rest;
const xyz=(k:string)=>new V().fromArray(ref[k]);
const axis=(k:string)=>new Q().fromArray(ref[k],3).normalize();
const sides=["left","right"];

function orient(b:T.Bone,q:T.Quaternion){
 b.quaternion.copy(rot(b.parent!).invert().multiply(q)).normalize();
 b.updateWorldMatrix(false,true);
}
function aim(b:T.Bone,tip:T.Bone,target:T.Vector3){
 const origin=pos(b),u=pos(tip).sub(origin),v=target.clone().sub(origin);
 if(u.lengthSq()*v.lengthSq()<1e-15)return;
 orient(b,new Q().setFromUnitVectors(u.normalize(),v.normalize()).multiply(rot(b)));
}

// Analytic two-link IK with the animated bend plane and a fallback near extension.
function solve(chain:Chain,goal:T.Vector3,heading:T.Quaternion){
 const {a,b,c,arm,side}=chain;
 const start=pos(a),mid=pos(b),end=pos(c),keep=rot(c);
 const l1=start.distanceTo(mid),l2=mid.distanceTo(end);
 if(Math.min(l1,l2)<1e-6||end.distanceToSquared(goal)<1e-12)return;
 const direction=goal.clone().sub(start);
 if(direction.lengthSq()<1e-12)return;
 const distance=clamp(direction.length(),Math.abs(l1-l2)+1e-6,(l1+l2)*.99999);
 direction.normalize();
 const pole=mid.sub(start);
 pole.addScaledVector(direction,-pole.dot(direction));
 const fallback=new V(arm?(side==="left"?.4:-.4):0,arm?-.55:0,arm?-1:1).applyQuaternion(heading);
 fallback.addScaledVector(direction,-fallback.dot(direction));
 if(pole.length()<.025*l1)pole.lerp(fallback.normalize().multiplyScalar(.025*l1),1-smooth(pole.length()/(.025*l1)));
 if(pole.lengthSq()<1e-12)return;
 const x=(l1*l1-l2*l2+distance*distance)/(2*distance);
 const elbow=start.clone().addScaledVector(direction,x).addScaledVector(pole.normalize(),Math.sqrt(Math.max(0,l1*l1-x*x)));
 aim(a,b,elbow);
 aim(b,c,start.addScaledVector(direction,distance));
 orient(c,keep);
}

function locks(points:T.Vector3[],heights:number[],len:number,fps:number,stationary:boolean){
 const result:(Goal|undefined)[]=new Array(points.length);
 const edge=Math.max(2,Math.round(.09*fps));
 const active=points.map((p,i)=>{
   const d=points[Math.min(i+1,points.length-1)].clone().sub(points[Math.max(0,i-1)]);
   return heights[i]<len*.056&&Math.abs(d.y)*fps/2<len*.56&&Math.hypot(d.x,d.z)*fps/2<len*1.05;
 });
 for(let i=1;i<active.length-1;i++)if(active[i-1]&&active[i+1])active[i]=true;
 for(let a=0;a<active.length;){
   if(!active[a]){a++;continue}
   let end=a+1;
   while(active[end]&&points[end].distanceTo(points[a])<len*.31)end++;
   if(end-a>=Math.max(2,Math.round(fps*.075))){
     const anchor=new V();
     for(let i=a;i<end;i++)anchor.add(points[i]);
     anchor.divideScalar(end-a);
     for(let i=Math.max(0,a-edge);i<Math.min(points.length,end+edge);i++){
       const w=smooth(1-Math.max(a-i,i-end+1,0)/(edge+1));
       if((result[i]?.weight??0)>=w)continue;
       const point=stationary?points[i].clone():anchor.clone();
       point.y=points[i].y-heights[i];
       result[i]={point,weight:w,flat:i>=a&&i<end};
     }
   }
   a=end;
 }
 return result;
}

function descendant(node:T.Object3D,ancestor:T.Object3D){
 for(let p:T.Object3D|null=node;p;p=p.parent)if(p===ancestor)return true;
 return false;
}

function twists(root:T.Object3D,chains:Chain[]){
 const jobs:{bone:T.Bone,rest:T.Quaternion,apply:()=>void}[]=[];
 const used=new Set<T.Bone>();
 for(const chain of chains)for(const upper of [true,false]){
   const {side,arm}=chain;
   const driver=upper?chain.a:chain.b, tip=upper?chain.b:chain.c;
   const check=arm?(upper?/upperarm|uparm|armtwist/:/lowerarm|forearm/):(upper?/thigh|upperleg|upleg/:/calf|shin|lowerleg/);
   const helpers:T.Bone[]=[];
   driver.traverse(b=>{
     if(!(b instanceof T.Bone)||b===driver||used.has(b)||descendant(b,tip))return;
     const name=b.name.toLowerCase().replace(/[^a-z0-9]/g,"");
     if(!/twist|roll/.test(name)||!check.test(name))return;
     used.add(b);helpers.push(b);
   });
   const base=driver.quaternion.clone();
   const local=pos(tip).sub(pos(driver)).normalize().applyQuaternion(rot(driver).invert());
   helpers.forEach((bone,i)=>{
     const rest=bone.quaternion.clone();
     const inline=descendant(tip,bone);
     const amount=(i+1)/(helpers.length+1);
     jobs.push({bone,rest,apply(){
       const difference=base.clone().invert().multiply(driver.quaternion);
       const dot=difference.x*local.x+difference.y*local.y+difference.z*local.z;
       let angle=2*Math.atan2(dot,difference.w);
       angle=Math.atan2(Math.sin(angle),Math.cos(angle));
       const keep=rot(tip);
       const worldAxis=pos(tip).sub(pos(driver)).normalize();
       const fraction=inline?(i===0?amount-1:1/(helpers.length+1)):amount-1;
       orient(bone,new Q().setFromAxisAngle(worldAxis,angle*fraction).multiply(rot(bone)));
       if(inline)orient(tip,keep);
     }});
   });
 }
 return jobs;
}

// Reconstruct the reference wrist relative to its upper arm, independent of target lengths.
function wrist(side:string,keys:string[],row:number[][]){
 const path=["hips","spine","chest","upper_chest",side+"_clavicle",side+"_upper_arm",side+"_forearm",side+"_hand"];
 const rotation=new Q(),offset=new V();
 for(let i=0;i<path.length-1;i++){
   const k=path[i],r=row[keys.indexOf(k)];
   if(r){
     const basis=axis(k);
     rotation.multiply(basis.clone().multiply(new Q().setFromEuler(new T.Euler(r[0],r[1],r[2]))).multiply(basis.invert()));
   }
   if(i>=5)offset.add(xyz(path[i+1]).sub(xyz(k)).applyQuaternion(rotation));
 }
 return offset;
}

export function prepareIK(scene:T.Object3D,m:Motion,profile:Profile=defaults){
 const keys=m.canonical_joints,solver=retarget(scene,keys,profile);
 const root=solver.rest;
 root.updateMatrixWorld(true);
 const mapped=mapBones(root,keys,profile.manual);
 const bone=(s:string)=>mapped[keys.indexOf(s)];
 const hips=bone("hips");
 const arms:Chain[]=[],legs:Chain[]=[];
 for(const side of sides)for(const arm of [true,false]){
   const [a,b,c]=(arm?["upper_arm","forearm","hand"]:["upper_leg","lower_leg","foot"]).map(k=>bone(side+"_"+k));
   if(!a||!b||!c||!descendant(b,a)||!descendant(c,b))continue;
   const len=pos(a).distanceTo(pos(b))+pos(b).distanceTo(pos(c));
   if(len>.001)(arm?arms:legs).push({a,b,c,len,side,arm});
 }
 const jobs=twists(root,[...legs,...arms]);
 const extras=jobs.map(j=>scene.getObjectByName(j.bone.name) as T.Bone);
 const base=(i:number,row=m.body_rotations[i])=>{
   for(const job of jobs)job.bone.quaternion.copy(job.rest);
   mapped.forEach((b,j)=>{if(b)solver.rotation(j,row[j],b.quaternion)});
   if(hips)solver.translation(m.root_translation[i],hips.position);
   root.updateMatrixWorld(true);
 };
 const feet=legs.map(chain=>{
   const toe=bone(chain.side+"_toe");
   return {chain,toe,ankle:pos(chain.c).y,sole:toe?pos(toe).y:0,points:[] as T.Vector3[],heights:[] as number[],goals:[] as (Goal|undefined)[]};
 });
 const stationary=m.root_translation.every(v=>Math.hypot(v[0],v[2])<.001)&&!!m.timeline?.actions?.some(a=>/walk|run|jog/i.test(a));
 if(profile.feet!==false&&(profile.lock??1)>0&&hips&&legs.length&&!m.lounge){
   for(let i=0;i<m.frame_count;i++){
     base(i);
     for(const f of feet){
       const p=pos(f.chain.c);
       f.points.push(p);
       f.heights.push(Math.min(p.y-f.ankle,f.toe?pos(f.toe).y-f.sole:Infinity));
     }
   }
   for(const f of feet)f.goals=locks(f.points,f.heights,f.chain.len,m.fps,stationary);
 }
 const worldToParent=hips?.parent?new T.Matrix3().setFromMatrix4(hips.parent.matrixWorld).invert():new T.Matrix3();
 const scalar=legs.length?legs.reduce((s,l)=>s+l.len,0)/legs.length:1;
 const strength=profile.lock??1;
 function apply(i:number,row=m.body_rotations[i]){
   base(i,row);
   const goals=feet.map(f=>{
     const g=f.goals[i],h=f.heights[i];
     if(g)return pos(f.chain.c).lerp(g.point,g.weight*strength);
     if(h<0)return pos(f.chain.c).add(new V(0,-h*strength,0));
   });
   if(hips&&goals.some(Boolean)){
     const correction=new V();
     for(let pass=0;pass<3;pass++)feet.forEach(({chain},index)=>{
       const target=goals[index];if(!target)return;
       const delta=target.clone().sub(pos(chain.a)).sub(correction);
       const excess=delta.length()-chain.len*.998;
       if(excess>0)correction.addScaledVector(delta.normalize(),excess);
     });
     correction.clampLength(0,scalar*.085);
     hips.position.add(correction.applyMatrix3(worldToParent));hips.updateWorldMatrix(false,true);
     feet.forEach(({chain},k)=>{if(goals[k])solve(chain,goals[k]!,solver.heading)});
   }
   if(profile.hands!==false)for(const arm of arms){
     const pin=profile.pins?.[m.id+":"+arm.side];
     const target=pos(arm.c);
     if(!m.fridge&&!m.lounge&&legs.length){
       const refLen=xyz("left_upper_leg").distanceTo(xyz("left_lower_leg"))+xyz("left_lower_leg").distanceTo(xyz("left_foot"));
       const offset=wrist(arm.side,keys,row).applyQuaternion(solver.heading).multiplyScalar(scalar/refLen);
       const ideal=pos(arm.a).add(offset.clampLength(0,arm.len*.995));
       target.lerp(ideal,.78);
     }
     if(pin&&i>=pin.start&&i<=pin.end){
       const ease=Math.min(pin.start===0?1:(i-pin.start+1)/(.1*m.fps),pin.end>=m.frame_count-1?1:(pin.end-i+1)/(.1*m.fps));
       target.lerp(new V().fromArray(pin.point),pin.weight*smooth(ease));
     }
     solve(arm,target,solver.heading);
   }
   if(profile.twist!==false)for(const job of jobs)job.apply();
   mapped.forEach((b,j)=>{if(b)solver.bones[j]!.quaternion.copy(b.quaternion)});
   if(hips)solver.bones[keys.indexOf("hips")]!.position.copy(hips.position);
   jobs.forEach((job,j)=>extras[j].quaternion.copy(job.bone.quaternion));
 }
 return {apply,extras,feet,bones:solver.bones,arms,hips,scale:scalar};
}
