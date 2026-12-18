export const ARKIT_CHANNELS = [
  "browDownLeft","browDownRight","browInnerUp","browOuterUpLeft","browOuterUpRight",
  "cheekPuff","cheekSquintLeft","cheekSquintRight","eyeBlinkLeft","eyeBlinkRight",
  "eyeLookDownLeft","eyeLookDownRight","eyeLookInLeft","eyeLookInRight",
  "eyeLookOutLeft","eyeLookOutRight","eyeLookUpLeft","eyeLookUpRight",
  "eyeSquintLeft","eyeSquintRight","eyeWideLeft","eyeWideRight",
  "jawForward","jawLeft","jawOpen","jawRight","mouthClose","mouthDimpleLeft",
  "mouthDimpleRight","mouthFrownLeft","mouthFrownRight","mouthFunnel",
  "mouthLeft","mouthLowerDownLeft","mouthLowerDownRight","mouthPressLeft",
  "mouthPressRight","mouthPucker","mouthRight","mouthRollLower","mouthRollUpper",
  "mouthShrugLower","mouthShrugUpper","mouthSmileLeft","mouthSmileRight",
  "mouthStretchLeft","mouthStretchRight","mouthUpperUpLeft","mouthUpperUpRight",
  "noseSneerLeft","noseSneerRight","tongueOut",
] as const;
export type FaceChannel = typeof ARKIT_CHANNELS[number];
export type FaceConfig = {
  shapes: Record<string,string>;
  bones: Record<string,string>;
  boneOffsets: Record<string,{x:number;y:number;z:number}>;
  eyes: {left:string;right:string};
  gain: number;
  jawGain: number;
  smoothing: number;
  blinkRate: number;
  mirror: boolean;
};
export type FaceFrame = Record<string,number>;
export type FacePreview = {frames:FaceFrame[];fps:number;started:number;gaze:{x:number;y:number}};
export const faceKey=(value:string)=>value.toLowerCase().replace(/^arkit/,"").replace(/^ctrl(?:_expressions)?/,"").replace(/[^a-z0-9]/g,"");
const canon = new Map<string,string>();
function alias(channel:FaceChannel,...names:string[]){
  for(const name of [channel,...names])canon.set(faceKey(name),channel);
  const meta=channel.replace(/Left$/,"L").replace(/Right$/,"R");
  canon.set(faceKey("CTRL_expressions_"+meta.replace(/([a-z])([A-Z])/g,"$1_$2")) ,channel);
}
for(const channel of ARKIT_CHANNELS) alias(channel);
const synonyms:Record<string,string[]> = {
  browDownLeft:["browDown_L","browDown_L_","browDownLeft","browDownL"],
  browDownRight:["browDown_R","browDownR"],browInnerUp:["browInnerUp"],
  browOuterUpLeft:["browOuterUp_L","browOuterUpL"],browOuterUpRight:["browOuterUp_R","browOuterUpR"],
  eyeBlinkLeft:["eyeBlink_L","eyeBlinkL","blinkLeft","eyeBlinkLeft"],eyeBlinkRight:["eyeBlink_R","eyeBlinkR","blinkRight"],
  eyeLookInLeft:["eyeLookIn_L","eyeLookInL"],eyeLookInRight:["eyeLookIn_R","eyeLookInR"],
  eyeLookOutLeft:["eyeLookOut_L","eyeLookOutL"],eyeLookOutRight:["eyeLookOut_R","eyeLookOutR"],
  eyeLookUpLeft:["eyeLookUp_L","eyeLookUpL"],eyeLookUpRight:["eyeLookUp_R","eyeLookUpR"],
  eyeLookDownLeft:["eyeLookDown_L","eyeLookDownL"],eyeLookDownRight:["eyeLookDown_R","eyeLookDownR"],
  jawOpen:["jawOpen","jaw_open","JawOpen","viseme_aa","viseme_AA"],
  mouthSmileLeft:["mouthSmile_L","mouthSmileL","smileLeft","leftMouthSmile"],
  mouthSmileRight:["mouthSmile_R","mouthSmileR","smileRight","rightMouthSmile"],
  mouthFrownLeft:["mouthFrown_L","mouthFrownL"],mouthFrownRight:["mouthFrown_R","mouthFrownR"],
  mouthFunnel:["mouthFunnel","viseme_oh","viseme_O"],mouthPucker:["mouthPucker","viseme_ou","viseme_U"],
  mouthClose:["mouthClose","viseme_mbp","viseme_PP"],mouthPressLeft:["mouthPress_L"],mouthPressRight:["mouthPress_R"],
  mouthUpperUpLeft:["mouthUpperUp_L"],mouthUpperUpRight:["mouthUpperUp_R"],
  mouthLowerDownLeft:["mouthLowerDown_L"],mouthLowerDownRight:["mouthLowerDown_R"],
  cheekPuff:["cheekPuff"],eyeWideLeft:["eyeWide_L"],eyeWideRight:["eyeWide_R"],
};
for(const [channel,names] of Object.entries(synonyms))for(const name of names)canon.set(faceKey(name),channel);
export function canonicalFace(name:string):string|undefined {
  const key=faceKey(name);
  if(canon.has(key))return canon.get(key);
  for(const channel of ARKIT_CHANNELS)if(key.includes(faceKey(channel)))return channel;
  const semantic=[
    ["mouthsmileleft","mouthSmileLeft"],["mouthsmileright","mouthSmileRight"],
    ["mouthfrownleft","mouthFrownLeft"],["mouthfrownright","mouthFrownRight"],
    ["eyeblinkleft","eyeBlinkLeft"],["eyeblinkright","eyeBlinkRight"],
    ["jawopen","jawOpen"],["mouthfunnel","mouthFunnel"],["mouthpucker","mouthPucker"],
  ];
  return semantic.find(([part])=>key.endsWith(part))?.[1];
}
export const faceBones=(names:string[])=>names.filter(name=>/(face|facial|jaw|mandible|eye|eyelid|brow|lip|mouth|cheek|tongue|nose)/i.test(name));
export function faceBonePose(name:string,rest:import("three").Euler,values:Map<string,number>,jawGain=.36){
  const out=rest.clone();
  const left=name.endsWith("Left")||name.endsWith("_L")||name.endsWith(".L");
  const side=left?"Left":"Right";
  const val=(channel:string)=>Math.max(0,Math.min(1.5,values.get(channel)??0));
  if(/jaw|mandible/i.test(name))out.x+=val("jawOpen")*jawGain+val("jawForward")*.08;
  if(/eyelid/i.test(name))out.x+=val("eyeBlink"+side)*.24-val("eyeWide"+side)*.1;
  if(/eyebrow|brow/i.test(name)){
    out.x+=val("browDown"+side)*.14-val("browOuterUp"+side)*.17-val("browInnerUp")*.1;
  }
  if(/mouth|lip|corner/i.test(name)){
    out.x+=val("mouthFrown"+side)*.12-val("mouthSmile"+side)*.16;
    out.y+=(left?1:-1)*(.1*val("mouthSmile"+side)-.12*val("mouthPucker"));
    out.z+=val("mouthFunnel")*.05;
  }
  return out;
}
function boneChannel(name:string):string|undefined{
  const n=faceKey(name);
  const isRight=n.includes("right")||n.startsWith("facialr")||n.endsWith("r");
  const isLeft=n.includes("left")||n.startsWith("faciall")||n.endsWith("l");
  if(/facejaw|jaw|mandible/.test(n))return "jawOpen";
  if(/eyelid/.test(n))return isRight?"eyeBlinkRight":"eyeBlinkLeft";
  if(/eyebrow|brow/.test(n))return isRight?"browOuterUpRight":"browOuterUpLeft";
  if(/(mouth|lip).*(corner|smile|pull|raise|depress|left|right)/.test(n))return isRight&&!isLeft?"mouthSmileRight":"mouthSmileLeft";
  return undefined;
}
export function autoFaceConfig(bones:string[],shapes:string[],previous?:FaceConfig):FaceConfig{
  const result:FaceConfig={...(previous??{}),gain:previous?.gain??1,jawGain:previous?.jawGain??.36,smoothing:previous?.smoothing??.035,blinkRate:previous?.blinkRate??.22,mirror:previous?.mirror??false,
    shapes:{...previous?.shapes},bones:{...previous?.bones},boneOffsets:{...previous?.boneOffsets},eyes:{left:previous?.eyes?.left??"",right:previous?.eyes?.right??""}};
  for(const channel of ARKIT_CHANNELS){
    if(result.shapes[channel]&&!shapes.includes(result.shapes[channel]))delete result.shapes[channel];
    if(result.bones[channel]&&!bones.includes(result.bones[channel]))delete result.bones[channel];
    if(!result.shapes[channel]){
      const exact=shapes.find(shape=>canonicalFace(shape)===channel);
      if(exact)result.shapes[channel]=exact;
    }
    if(!result.bones[channel]&&!result.shapes[channel]){
      const exact=bones.find(bone=>canonicalFace(bone)===channel);
      const semantic=bones.find(bone=>boneChannel(bone)===channel);
      const generated=bones.find(bone=>channel==="jawOpen"?/facejaw/i.test(bone):channel.startsWith("mouthSmile")?new RegExp("facemouth"+(channel.endsWith("Left")?"left":"right"),"i").test(bone):channel.startsWith("eyeBlink")?new RegExp("faceeyelid"+(channel.endsWith("Left")?"left":"right"),"i").test(bone):channel.startsWith("brow")?new RegExp("facebrow"+(channel.endsWith("Right")?"right":"left"),"i").test(bone):false);
      const chosen=exact??semantic??generated;
      if(chosen)result.bones[channel]=chosen;
    }
  }
  for(const side of ["left","right"] as const){
    if(result.eyes[side]&&!bones.includes(result.eyes[side]))result.eyes[side]="";
    if(!result.eyes[side])result.eyes[side]=bones.find(n=>new RegExp("faceeye"+side+"|facial.*"+side+".*eye|facial"+(side==="left"?"l":"r")+".*eye|(?:^|[_.])"+side+"eye","i").test(n))??"";
  }
  for(const name of Object.keys(result.boneOffsets))if(!bones.includes(name))delete result.boneOffsets[name];
  return result;
}
export function loadFaceConfig(id:string,bones:string[],shapes:string[]):FaceConfig{
  try{
    const saved=localStorage.getItem("motionforge.face.v1."+id);
    return autoFaceConfig(bones,shapes,saved?JSON.parse(saved):undefined);
  }catch{return autoFaceConfig(bones,shapes);}
}
const smooth=(t:number)=>t*t*(3-2*t);
function viseme(ch:string):FaceFrame{
  const out:FaceFrame={};
  const set=(key:string,value:number)=>out[key]=value;
  if(/[mbp]|[مبپ]/i.test(ch)){set("mouthClose",.92);set("jawOpen",.035);}
  else if(/[fv]|[ف]/i.test(ch)){set("mouthUpperUpLeft",.38);set("mouthUpperUpRight",.38);set("jawOpen",.12);}
  else if(/[ouyw]|[وو]/i.test(ch)){set("mouthFunnel",.58);set("mouthPucker",.3);set("jawOpen",.22);}
  else if(/[ei]|[یئ]/i.test(ch)){set("mouthSmileLeft",.3);set("mouthSmileRight",.3);set("jawOpen",.2);}
  else if(/[aáâæ]|[اآعح]/i.test(ch)){set("jawOpen",.72);set("mouthFunnel",.05);}
  else {set("jawOpen",.24);set("mouthClose",.08);}
  return out;
}
export function dialogueFrames(text:string,duration:number,fps:number,blinkRate=.22):FaceFrame[]{
  const frames:FaceFrame[]=[],letters=[...text].filter(c=>/[\p{L}\p{N}]/u.test(c)),total=Math.max(1,Math.round(duration*fps));
  if(!letters.length)return Array.from({length:total},()=>({}));
  const tokens=letters.map(viseme),centers=tokens.map((_,i)=>(i+.5)*total/tokens.length);
  for(let f=0;f<total;f++){
    const right=Math.min(centers.findIndex(x=>x>=f),tokens.length-1),r=right<0?tokens.length-1:right,left=Math.max(0,r-1);
    const t=smooth(Math.max(0,Math.min(1,(f-centers[left])/Math.max(1,centers[r]-centers[left]))));
    const values:FaceFrame={};
    for(const key of new Set([...Object.keys(tokens[left]),...Object.keys(tokens[r])])){
      values[key]=(tokens[left][key]??0)*(1-t)+(tokens[r][key]??0)*t;
    }
    const blink=blinkRate>0&&f>0&&f%Math.max(1,Math.round(fps*(3.6-blinkRate*2)))<2?1:0;
    values.eyeBlinkLeft=blink;values.eyeBlinkRight=blink;
    frames.push(values);
  }
  return frames;
}
export function expressionFrames(name:string,intensity:number,fps:number,duration=2):FaceFrame[]{
  const frames=Array.from({length:Math.max(1,Math.round(fps*duration))},()=>({} as FaceFrame));
  const w=Math.max(0,Math.min(1,intensity));
  const templates:Record<string,FaceFrame>={
    Neutral:{},Happy:{mouthSmileLeft:w,mouthSmileRight:w,cheekSquintLeft:.24*w,cheekSquintRight:.24*w},
    Angry:{browDownLeft:w,browDownRight:w,jawForward:.22*w,mouthFrownLeft:.35*w,mouthFrownRight:.35*w},
    Sad:{browInnerUp:.68*w,mouthFrownLeft:.72*w,mouthFrownRight:.72*w},
    Surprise:{browInnerUp:w,browOuterUpLeft:w,browOuterUpRight:w,eyeWideLeft:.65*w,eyeWideRight:.65*w,jawOpen:.45*w},
    Blink:{eyeBlinkLeft:1,eyeBlinkRight:1},
  };
  const values=templates[name]??templates.Neutral;
  frames.forEach((frame,i)=>{const envelope=Math.min(1,(i+1)/Math.max(1,fps*.15),(frames.length-i)/Math.max(1,fps*.15));for(const [k,v] of Object.entries(values))frame[k]=v*envelope;});
  return frames;
}
