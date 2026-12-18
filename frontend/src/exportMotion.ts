import {facePose} from "./facePose";
import {prepareIK} from "./ik";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { retarget, normalizeRigName, type Profile } from "./rig";
import type { Motion } from "./App";
import { kitchen, lounge } from "./kitchen";

export async function exportMotion(url:string, motion:Motion, format:"glb"|"fbx", api:string, profile?:Profile) {
  // Load a clean bind pose. Never mutate the running viewport.
  const {scene} = await new GLTFLoader().loadAsync(url);
  scene.updateMatrixWorld(true);
  const solver = prepareIK(scene,motion,profile);
  const bones = solver.bones;
  const tracks: THREE.KeyframeTrack[]=[];
  const times = Array.from({length:motion.frame_count+1},(_,i)=>i/(motion.fps*(motion.speed ?? 1)));
  const indices = times.map((_,i)=>Math.min(i,motion.frame_count-1));
  if(motion.lounge) scene.add(lounge(motion.lounge));
  if(motion.fridge) {
    const data=motion.fridge, props=kitchen(data.scale);
    scene.add(props.scene);
    for (const part of [props.door,props.bottle]) {
      const rotations=indices.flatMap(i=>{props.pose(data.frames[i]);return part.quaternion.toArray();});
      tracks.push(new THREE.QuaternionKeyframeTrack(part.uuid+".quaternion",times,rotations));
    }
    const positions=indices.flatMap(i=>{props.pose(data.frames[i]);return props.bottle.position.toArray();});
    tracks.push(new THREE.VectorKeyframeTrack(props.bottle.uuid+".position",times,positions));
    props.pose(data.frames[0]);
  }
  const channels = motion.face_channels.map(normalizeRigName);
  
  const euler = new THREE.Euler(), q = new THREE.Quaternion();
  if(motion.available_channels.body){
    const driven=[...bones,...solver.extras].filter((b):b is THREE.Bone=>!!b);
    const rest=driven.map(b=>b.quaternion.clone());
    const hips=bones[motion.canonical_joints.indexOf("hips")],origin=hips?.position.clone();
    const values=driven.map(()=>[] as number[]),translations:number[]=[];
    for(const i of indices){
      solver.apply(i);
      driven.forEach((b,j)=>values[j].push(...b.quaternion.toArray()));
      if(hips)translations.push(...hips.position.toArray());
    }
    driven.forEach((b,j)=>{
      b.quaternion.copy(rest[j]);
      tracks.push(new THREE.QuaternionKeyframeTrack(b.uuid+".quaternion",times,values[j]));
    });
    if(hips&&origin){
      hips.position.copy(origin);
      tracks.push(new THREE.VectorKeyframeTrack(hips.uuid+".position",times,translations));
    }
    scene.updateMatrixWorld(true);
  }
  if (motion.available_channels.facial) scene.traverse(obj=>{
    if (obj instanceof THREE.Mesh && obj.morphTargetDictionary && obj.morphTargetInfluences) {
      const entries=Object.entries(obj.morphTargetDictionary as Record<string,number>)
        .map(([name,j])=>[channels.indexOf(normalizeRigName(name)),j]).filter(([k])=>k>=0);
      if (entries.length) {
        const weights=indices.flatMap(i=>{
          const row=[...obj.morphTargetInfluences!];
          entries.forEach(([k,j])=>row[j]=motion.facial_weights[i][k]);
          return row;
        });
        tracks.push(new THREE.NumberKeyframeTrack(obj.uuid+".morphTargetInfluences",times,weights));
      }
    }
    if (obj instanceof THREE.Bone && /jaw|mandible|^mixamorigFace/i.test(obj.name)) {
      const values=indices.flatMap(i=>{
        euler.copy(facePose(obj.name,obj.rotation,new Map(channels.map((c,k)=>[c,motion.facial_weights[i]?.[k]??0]))));
        return q.setFromEuler(euler).toArray();
      });
      tracks.push(new THREE.QuaternionKeyframeTrack(obj.uuid+".quaternion",times,values));
    }
  });
  if(!tracks.length) throw Error("The character has no matching animation channels.");
  const clip=new THREE.AnimationClip("MotionForge",motion.duration,tracks);
  const binary=await new GLTFExporter().parseAsync(scene,{binary:true,animations:[clip],onlyVisible:false});
  if (!(binary instanceof ArrayBuffer)) throw Error("GLB export failed.");
  const parsed = await new GLTFLoader().parseAsync(binary,"");
  if(!parsed.animations[0]?.tracks.length) throw Error("Export contains no animation.");
  let file=new Blob([binary],{type:"model/gltf-binary"});
  if(format==="fbx"){
    const form=new FormData();
    form.append("animation",file,"animation.glb");
    const response=await fetch(api+"/animations/"+motion.id+"/fbx",{method:"POST",body:form});
    if(!response.ok){
      const error=await response.json().catch(()=>null);
      throw Error(error?.detail || "FBX conversion failed");
    }
    file=await response.blob();
    if(!(await file.slice(0,18).text()).startsWith("Kaydara FBX Binary")) throw Error("Invalid FBX output");
  }
  const link=document.createElement("a");
  link.href=URL.createObjectURL(file);
  link.download="MotionForge-"+motion.id.slice(0,8)+"."+format;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  return parsed.animations[0].tracks.length;
}
