import * as T from "three";
import canonical from "./bind.json";

export const joints=canonical.joints;
const ref:Record<string,number[]>=canonical.rest;
export type Pin={point:number[],start:number,end:number,weight:number};
export type Profile={feet?:boolean,hands?:boolean,twist?:boolean,lock?:number,pins?:Record<string,Pin>,manual:Record<string,string>,align:boolean,scale:number};
export const defaults:Profile={manual:{},align:true,scale:1};
export const keyFor=(id:string)=>"motionforge.rig.v1."+id;
export function profileFor(id:string):Profile {
  try {return JSON.parse(localStorage.getItem(keyFor(id))||"null")??defaults} catch {return defaults}
}
export const normalizeRigName=(name:string)=>name.toLowerCase().replace(/^mixamorig\d*/,"").replace(/[.]\d{3}$/,"").replace(/[^a-z0-9]/g,"");
const token=(name:string)=>name.toLowerCase().split(/[:|]/).pop()!.replace(/^mixamorig\d*/,"").replace(/[^a-z0-9]/g,"");
const names:Record<string,string[]>={
 root:["root","rootjoint"],hips:["hips","pelvis","defspine","spine"],
 spine:["spine","spine01","defspine001","spine001"],
 chest:["chest","spine1","spine02","defspine002","spine002"],
 upper_chest:["upperchest","spine2","spine05","spine03","spine3","defspine003","spine003"],
 neck:["neck","neck01","defspine004","spine004"],head:["head","defspine006","spine006"]
};
for(const side of ["left","right"]){
 const l=side[0];
 for(const [joint,unity,mix,ue,blender] of [
  ["clavicle","shoulder","shoulder","clavicle","shoulder"],
  ["upper_arm","upperarm","arm","upperarm","upperarm"],
  ["forearm","lowerarm","forearm","lowerarm","forearm"],
  ["hand","hand","hand","hand","hand"],
  ["upper_leg","upperleg","upleg","thigh","thigh"],
  ["lower_leg","lowerleg","leg","calf","shin"],
  ["foot","foot","foot","foot","foot"],
  ["toe","toes","toebase","ball","toe"]]){
   names[side+"_"+joint]=[side+unity,side+mix,side+ue,ue+l,"def"+blender+l,blender+l,l+ue,l+mix];
 }
 for(const finger of ["thumb","index","middle","ring","pinky"])for(let i=1;i<=3;i++){
   const f=finger==="pinky"?"little":finger, ph=["","proximal","intermediate","distal"][i];
   const blender=(finger==="thumb"?"":"f")+finger+"0"+i+l;
   names[side+"_"+finger+"_"+i]=[side+"hand"+finger+i,side+finger+i,side+f+ph,side+finger+ph,
    finger+"0"+i+l,"def"+blender,blender];
 }
}
export function detect(list:string[]){
 const tokens=new Set(list.map(token));
 const has=(id:string)=>tokens.has(id);
 if(list.some(x=>/mixamorig/i.test(x)))return "Mixamo";
 if(list.some(x=>/facial_c_|metahuman|corrective_root|thigh_corrective|clavicle_pec|upperarm_corrective|spine_04_latissimus/i.test(x)))return "MetaHuman Body";
 if(has("defspine")||has("defupperarml"))return "Blender Rigify";
 if(has("spine001")||has("upperarml")&&has("shinl"))return "Blender Meta-Rig";
 if(has("pelvis")&&has("upperarml"))return has("spine05")?"Unreal UE5":"Unreal UE4";
 if(has("leftupperarm")||has("leftupperleg")||has("leftlowerleg"))return "Unity Humanoid";
 if(has("leftarm")&&has("leftupleg"))return "Mixamo compatible";
 return "Custom humanoid";
}
export function resolve(list:string[],manual:Record<string,string>={},parents:Record<string,string>={}){
 const byToken=new Map<string,string>();
 for(const n of list)if(!byToken.has(token(n)))byToken.set(token(n),n);
 const result:Record<string,string>={},used=new Set<string>();
 for(const k of joints)if(manual[k]&&list.includes(manual[k])&&!used.has(manual[k])){
   result[k]=manual[k];used.add(manual[k]);
 }
 const meta=byToken.has("spine001")&&!byToken.has("defspine")&&!byToken.has("hips")&&!byToken.has("pelvis");
 for(const k of joints){
   if(Object.prototype.hasOwnProperty.call(manual,k))continue;
   const opts=meta&&k==="spine"?["spine001"]:names[k]??[token(k)];
   for(const v of opts){
     const n=byToken.get(v);
     if(n&&!used.has(n)){result[k]=n;used.add(n);break}
   }
 }
 // Infer an unnamed elbow or knee only when there is exactly one intervening joint.
 for(const side of ["left","right"])for(const [a,b,c] of [
   ["upper_arm","forearm","hand"],["upper_leg","lower_leg","foot"],["clavicle","upper_arm","forearm"]]){
   const k=side+"_"+b, child=result[side+"_"+c], parent=result[side+"_"+a];
   const mid=parents[child];
   if(parent&&child&&mid&&parents[mid]===parent&&list.includes(mid)&&!used.has(mid)&&!result[k]&&!(k in manual)&&!/twist|helper|corrective/i.test(mid)){
     result[k]=mid;used.add(mid);
   }
 }
 return result;
}
export function parentMap(scene:T.Object3D){
 const parents:Record<string,string>={};
 scene.traverse(b=>{if(b instanceof T.Bone&&b.parent instanceof T.Bone)parents[b.name]=b.parent.name});
 return parents;
}
function collect(scene:T.Object3D){
 const result:T.Bone[]=[];
 scene.traverse(o=>{if(o instanceof T.Bone)result.push(o)});
 return result;
}
export function mapBones(scene:T.Object3D,keys:string[],manual:Record<string,string>={}){
 const bones=collect(scene), mapping=resolve(bones.map(b=>b.name),manual,parentMap(scene));
 return keys.map(k=>bones.find(b=>b.name===mapping[k]));
}
const neutral=new WeakMap<T.Object3D,T.Object3D>();
function snapshot(scene:T.Object3D){
 // Copy transforms only. Sharing geometry or live poses would invalidate the bind frame.
 const dst=scene instanceof T.Bone?new T.Bone():new T.Object3D();
 dst.name=scene.name;dst.position.copy(scene.position);dst.quaternion.copy(scene.quaternion);dst.scale.copy(scene.scale);
 for(const child of scene.children)dst.add(snapshot(child));
 return dst;
}
const pos=(o:T.Object3D)=>o.getWorldPosition(new T.Vector3());
const rot=(o:T.Object3D)=>o.getWorldQuaternion(new T.Quaternion());
const source=(k:string)=>new T.Vector3().fromArray(ref[k]);
export function retarget(scene:T.Object3D,keys:string[],profile:Profile=defaults){
 if(!neutral.has(scene))neutral.set(scene,snapshot(scene));
 const rest=neutral.get(scene)!.clone(true);
 rest.updateMatrixWorld(true);
 const all=mapBones(rest,joints,profile.manual);
 const bone=(k:string)=>all[joints.indexOf(k)];
 const l=bone("left_upper_leg"),r=bone("right_upper_leg");
 const axis=l&&r?pos(l).sub(pos(r)):new T.Vector3(1,0,0);
 axis.y=0;
 const heading=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),Math.atan2(-axis.z,axis.x));
 const length=(s:string)=>[s+"_upper_leg",s+"_lower_leg",s+"_foot"];
 const ratios:number[]=[];
 for(const side of ["left","right"]){
   const [a,b,c]=length(side), x=bone(a),y=bone(b),z=bone(c);
   if(x&&y&&z)ratios.push((pos(x).distanceTo(pos(y))+pos(y).distanceTo(pos(z)))/
     (source(a).distanceTo(source(b))+source(b).distanceTo(source(c))));
   if(!profile.align)continue;
   for(const [from,to] of [["upper_arm","forearm"],["forearm","hand"]]){
     const k=side+"_"+from,j=side+"_"+to,u=bone(k),v=bone(j);
     if(!u||!v||!u.parent)continue;
     const actual=pos(v).sub(pos(u)).normalize(),desired=source(j).sub(source(k)).normalize().applyQuaternion(heading);
     if(actual.lengthSq()<.5)continue;
     const swing=new T.Quaternion().setFromUnitVectors(actual,desired);
     u.quaternion.copy(rot(u.parent).invert().multiply(swing).multiply(rot(u)));
     u.updateMatrixWorld(true);
   }
 }
 const scale=profile.scale*(ratios.length?ratios.reduce((a,b)=>a+b)/ratios.length:1);
 const bones=mapBones(scene,keys,profile.manual);
 const frames=keys.map(k=>{
   const target=bone(k);
   if(!target)return;
   const basis=ref[k]&&profile.align?rot(target).invert().multiply(heading).multiply(new T.Quaternion().fromArray(ref[k],3).normalize()):new T.Quaternion();
   return {pre:target.quaternion.clone().multiply(basis),post:basis.clone().invert()};
 });
 const hips=bone("hips");
 const inverse=new T.Matrix3().setFromMatrix4(hips?.parent?.matrixWorld??new T.Matrix4()).invert();
 const euler=new T.Euler();
 return {bones,scale,heading,rest:neutral.get(scene)!.clone(true),rotation(j:number,row:number[],out:T.Quaternion){
   const f=frames[j]!;
   return out.setFromEuler(euler.set(row[0],row[1],row[2],"XYZ")).premultiply(f.pre).multiply(f.post).normalize();
 },translation(row:number[],out:T.Vector3){
   return out.fromArray(row).multiplyScalar(scale).applyQuaternion(heading).applyMatrix3(inverse).add(hips!.position);
 }};
}
