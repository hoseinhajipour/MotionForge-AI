import {prepareIK} from "./ik";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { retarget, normalizeRigName, type Profile } from "./rig";
import type { Motion } from "./App";
import { kitchen, lounge } from "./kitchen";
import {autoFaceConfig,canonicalFace,faceBonePose,faceBones,type FaceConfig} from "./facialRig";

export async function exportMotion(url:string, motion:Motion, format:"glb"|"fbx", api:string, profile?:Profile, faceProfile?:FaceConfig) {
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
  const morphNames:string[]=[],boneNames:string[]=[];
  scene.traverse(obj=>{
    if((obj as THREE.Bone).isBone)boneNames.push(obj.name);
    if(obj instanceof THREE.Mesh&&obj.morphTargetDictionary)morphNames.push(...Object.keys(obj.morphTargetDictionary));
  });
  const faceConfig=faceProfile??autoFaceConfig(faceBones(boneNames),morphNames);
  const faceHeight=new THREE.Box3().setFromObject(scene).getSize(new THREE.Vector3()).y;
  scene.traverse(obj=>{
    if(!(obj as THREE.Bone).isBone)return;
    const bone=obj as THREE.Bone,offset=faceConfig.boneOffsets?.[bone.name];
    if(offset)bone.position.add(new THREE.Vector3(offset.x,offset.y,offset.z).multiplyScalar(faceHeight));
  });
  scene.updateMatrixWorld(true);
  const channelMap=motion.face_channels.map(canonicalFace);
  const valuesAt=(frame:number)=>new Map(channelMap.flatMap((channel,k)=>channel?[[channel,motion.facial_weights[frame]?.[k]??0] as const]:[]));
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
      const entries=Object.entries(faceConfig.shapes)
        .flatMap(([channel,target])=>target&&obj.morphTargetDictionary?.[target]!==undefined?[[channel,obj.morphTargetDictionary[target]] as const]:[]);
      if (entries.length) {
        const weights=indices.flatMap(i=>{
          const row=[...obj.morphTargetInfluences!];
          entries.forEach(([channel,j])=>row[j]=valuesAt(i).get(channel)??0);
          return row;
        });
        tracks.push(new THREE.NumberKeyframeTrack(obj.uuid+".morphTargetInfluences",times,weights));
      }
    }
    if ((obj as THREE.Bone).isBone && Object.values(faceConfig.bones).includes(obj.name)) {
      const bone=obj as THREE.Bone,rest=bone.rotation.clone();
      const values=indices.flatMap(i=>{
        const mapped=new Map(Object.entries(faceConfig.bones).filter(([,target])=>target===bone.name).map(([channel])=>[channel,valuesAt(i).get(channel)??0]));
        euler.copy(faceBonePose(bone.name,rest,mapped,faceConfig.jawGain));
        return q.setFromEuler(euler).toArray();
      });
      tracks.push(new THREE.QuaternionKeyframeTrack(bone.uuid+".quaternion",times,values));
    }
    if((obj as THREE.Bone).isBone&&(obj.name===faceConfig.eyes.left||obj.name===faceConfig.eyes.right)){
      const bone=obj as THREE.Bone,rest=bone.rotation.clone(),left=obj.name===faceConfig.eyes.left;
      const values=indices.flatMap(i=>{
        const v=valuesAt(i);
        const x=left?((v.get("eyeLookOutLeft")??0)+(v.get("eyeLookInRight")??0)-(v.get("eyeLookInLeft")??0)-(v.get("eyeLookOutRight")??0))*.5:
          ((v.get("eyeLookOutLeft")??0)+(v.get("eyeLookInRight")??0)-(v.get("eyeLookInLeft")??0)-(v.get("eyeLookOutRight")??0))*.5;
        const y=((v.get("eyeLookUpLeft")??0)+(v.get("eyeLookUpRight")??0)-(v.get("eyeLookDownLeft")??0)-(v.get("eyeLookDownRight")??0))*.5;
        euler.copy(rest);euler.y+=x*.32;euler.x-=y*.24;
        return q.setFromEuler(euler).toArray();
      });
      tracks.push(new THREE.QuaternionKeyframeTrack(bone.uuid+".quaternion",times,values));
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
