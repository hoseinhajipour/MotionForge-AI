import {useEffect,useMemo,useState} from "react";
import {Activity,AudioLines,Eye,Smile,ScanFace,SlidersHorizontal,Sparkles,Volume2} from "lucide-react";
import {autoFaceConfig,ARKIT_CHANNELS,dialogueFrames,expressionFrames,faceBones,type FaceConfig,type FaceFrame,type FacePreview} from "./facialRig";

const API="http://127.0.0.1:8010/api";
const CORE=["jawOpen","mouthClose","mouthFunnel","mouthPucker","mouthSmileLeft","mouthSmileRight","mouthFrownLeft","mouthFrownRight","eyeBlinkLeft","eyeBlinkRight","eyeLookUpLeft","eyeLookOutRight","browInnerUp","browDownLeft","browDownRight"];
const title=(name:string)=>name.replace(/([a-z])([A-Z])/g,"$1 $2");

export function FacialRetarget({id,url,bones,morphs,config,onChange,onPreview,mode="editor"}:{
 id:string;url:string|null;bones:string[];morphs:string[];config:FaceConfig;onChange:(value:FaceConfig)=>void;
 onPreview:(value:FacePreview|null)=>void;mode?:"editor"|"test";
}){
 const [detectedBones,setDetectedBones]=useState<string[]>([]);
 const [detectedShapes,setDetectedShapes]=useState<string[]>([]);
 const [adjustBone,setAdjustBone]=useState("");
 const [filter,setFilter]=useState("");
 const [showAll,setShowAll]=useState(false);
 const [tab,setTab]=useState<"mapping"|"preview">(mode==="test"?"preview":"mapping");
 const [phrase,setPhrase]=useState("Hello, how are you today?");
 const [seconds,setSeconds]=useState(3.2);
 const [language,setLanguage]=useState("auto");
 const [intensity,setIntensity]=useState(.82);
 const [gaze,setGaze]=useState({x:0,y:0});
 const [blink,setBlink]=useState(config.blinkRate);
 useEffect(()=>{setTab(mode==="test"?"preview":"mapping")},[mode]);
 useEffect(()=>{
   if(!url)return;
   let cancelled=false;
   import("three/addons/loaders/GLTFLoader.js").then(({GLTFLoader})=>new GLTFLoader().loadAsync(url)).then(({scene})=>{
     if(cancelled)return;
     const foundBones:string[]=[],foundShapes:string[]=[];
     scene.traverse((object:any)=>{
       if(object.isBone)foundBones.push(object.name);
       if(object.isMesh&&object.morphTargetDictionary)foundShapes.push(...Object.keys(object.morphTargetDictionary));
     });
     setDetectedBones(foundBones);setDetectedShapes([...new Set(foundShapes)]);
   }).catch(()=>{});
   return()=>{cancelled=true};
 },[url]);
 const allBones=useMemo(()=>[...new Set([...bones,...detectedBones])],[bones,detectedBones]);
 const allShapes=useMemo(()=>[...new Set([...morphs,...detectedShapes])],[morphs,detectedShapes]);
 const facial=useMemo(()=>faceBones(allBones),[allBones]);
 useEffect(()=>{if(!facial.includes(adjustBone))setAdjustBone(facial[0]??"")},[facial,adjustBone]);
 const mappedShapes=Object.keys(config.shapes).filter(key=>config.shapes[key]&&allShapes.includes(config.shapes[key])).length;
 const mappedBones=Object.keys(config.bones).filter(key=>config.bones[key]&&facial.includes(config.bones[key])).length;
 function update(next:Partial<FaceConfig>){onChange({...config,...next})}
 function play(frames:FaceFrame[],speech?:string){
   onPreview({frames,fps:30,started:performance.now(),gaze});
   if(speech&&"speechSynthesis" in window){
     window.speechSynthesis.cancel();
     const utterance=new SpeechSynthesisUtterance(speech);
     utterance.lang=language==="auto"?( /[\\u0600-\\u06ff]/.test(speech)?"fa-IR":"en-US"):language;
     const voices=window.speechSynthesis.getVoices();
     const voice=voices.find(item=>item.lang.toLowerCase()===utterance.lang.toLowerCase())
       ??voices.find(item=>item.lang.toLowerCase().startsWith(utterance.lang.slice(0,2)));
     if(voice)utterance.voice=voice;
     utterance.rate=1;window.speechSynthesis.speak(utterance);
   }
   window.setTimeout(()=>onPreview(null),frames.length/30*1000+120);
 }
 const names=showAll?ARKIT_CHANNELS.filter(name=>name.toLowerCase().includes(filter.toLowerCase())):CORE;
 return <div className="face-editor">
   <div className="face-heading"><div><ScanFace/><div><b>Facial retargeting</b><small>ARKit · MetaHuman · facial bones · visemes</small></div></div>
     <span className="face-health"><i/>{mappedShapes+mappedBones} mapped</span></div>
   <div className="face-tabs">
     <button aria-pressed={tab==="mapping"} onClick={()=>setTab("mapping")}><SlidersHorizontal/> Face mapping</button>
     <button aria-pressed={tab==="preview"} onClick={()=>setTab("preview")}><Activity/> Preview &amp; lip sync</button>
   </div>
   {tab==="mapping"?<>
     <div className="face-summary"><span><b>{allShapes.length}</b> blend shapes</span><span><b>{facial.length}</b> facial bones</span>
       <button className="secondary" onClick={()=>onChange(autoFaceConfig(facial,allShapes))}><Sparkles/> Auto detect</button></div>
     <p className="face-note">Raw meshes use scanned landmarks to place facial bones and bake expression targets from their poses. Existing ARKit and MetaHuman names are also detected. Replace any mapping below to correct it manually.</p>
     <div className="face-options">
       <label>Expression gain <b>{config.gain.toFixed(2)}×</b><input type="range" min="0" max="2" step=".05" value={config.gain} onChange={e=>update({gain:+e.target.value})}/></label>
       <label>Jaw opening <b>{config.jawGain.toFixed(2)}</b><input type="range" min=".05" max=".8" step=".01" value={config.jawGain} onChange={e=>update({jawGain:+e.target.value})}/></label>
       <label>Response smoothing <b>{Math.round(config.smoothing*1000)} ms</b><input type="range" min="0" max=".12" step=".005" value={config.smoothing} onChange={e=>update({smoothing:+e.target.value})}/></label>
       <label><input type="checkbox" checked={config.mirror} onChange={e=>update({mirror:e.target.checked})}/> Mirror left and right</label>
     </div>
     <div className="face-eyes">
       <Eye/><b>Eye pivots</b>
       {(["left","right"] as const).map(side=><label key={side}>{side}
         <select aria-label={side+" eye bone"} value={config.eyes[side]} onChange={e=>update({eyes:{...config.eyes,[side]:e.target.value}})}>
           <option value="">Automatic / unavailable</option>{facial.map(n=><option key={n}>{n}</option>)}
         </select>
       </label>)}
     </div>
     <div className="face-bone-position">
       <div className="face-section-label"><ScanFace/><b>Manual bone placement</b><span>Move a scanned facial pivot</span></div>
       <label>Face bone<select aria-label="Face bone to reposition" value={adjustBone} onChange={e=>setAdjustBone(e.target.value)}>
         {facial.map(name=><option key={name}>{name}</option>)}
       </select></label>
       {adjustBone&&(["x","y","z"] as const).map(axis=>{
         const value=config.boneOffsets?.[adjustBone]?.[axis]??0;
         return <label className="face-bone-axis" key={axis}><span>{axis.toUpperCase()} offset <b>{value.toFixed(3)} h</b></span>
           <input type="range" min="-.05" max=".05" step=".001" value={value} onChange={e=>update({boneOffsets:{...config.boneOffsets,[adjustBone]:{x:config.boneOffsets?.[adjustBone]?.x??0,y:config.boneOffsets?.[adjustBone]?.y??0,z:config.boneOffsets?.[adjustBone]?.z??0,[axis]:+e.target.value}}})}/>
         </label>;
       })}
       <small>Offsets are a fraction of character height and are saved with this character.</small>
       {adjustBone&&config.boneOffsets?.[adjustBone]&&<button className="text-button" onClick={()=>{const offsets={...config.boneOffsets};delete offsets[adjustBone];update({boneOffsets:offsets})}}>Reset this bone</button>}
     </div>
     <div className="face-channel-head"><b>{showAll?"All 52 ARKit channels":"Key controls"}</b>
       <button className="text-button" onClick={()=>setShowAll(!showAll)}>{showAll?"Show key controls":"Browse all channels"}</button></div>
     {showAll&&<input className="face-search" aria-label="Search ARKit channels" placeholder="Search channels" value={filter} onChange={e=>setFilter(e.target.value)}/>}
     <div className="face-map-list">{names.map(channel=><div className="face-map-row" key={channel}>
       <b>{title(channel)}</b>
       <label>Blend shape<select aria-label={channel+" blend shape"} value={config.shapes[channel]??""} onChange={e=>update({shapes:{...config.shapes,[channel]:e.target.value}})}>
         <option value="">Skip / auto animation</option>{allShapes.map(n=><option key={n}>{n}</option>)}
       </select></label>
       <label>Face bone<select aria-label={channel+" face bone"} value={config.bones[channel]??""} onChange={e=>update({bones:{...config.bones,[channel]:e.target.value}})}>
         <option value="">Skip / blend shapes only</option>{facial.map(n=><option key={n}>{n}</option>)}
       </select></label>
     </div>)}</div>
     <small className="face-footer">A channel can drive a blend shape, a bone, or both. The automatic map is saved for this character.</small>
   </>:<div className="face-audition">
     <div className="face-section-label"><Smile/><b>Expression test</b><span>Changes are visible in the viewport</span></div>
     <label>Expression strength <b>{Math.round(intensity*100)}%</b><input type="range" min="0" max="1" step=".01" value={intensity} onChange={e=>setIntensity(+e.target.value)}/></label>
     <div className="face-preset-grid">{["Neutral","Happy","Angry","Sad","Surprise","Blink"].map(name=>
       <button key={name} onClick={()=>play(expressionFrames(name,intensity,30))}><Smile/>{name}</button>)}</div>
     <div className="face-section-label"><AudioLines/><b>Dialogue and lip sync</b><span>Automatic text-to-viseme preview</span></div>
     <textarea aria-label="Dialogue for lip sync" dir="auto" maxLength={400} value={phrase} onChange={e=>setPhrase(e.target.value)}/>
     <div className="face-dialogue-options">
       <label>Speech language<select value={language} onChange={e=>setLanguage(e.target.value)}>
         <option value="auto">Auto detect</option><option value="en-US">English</option><option value="fa-IR">فارسی</option>
       </select></label>
       <label>Duration<input type="number" min=".5" max="15" step=".1" value={seconds} onChange={e=>setSeconds(Math.max(.5,Math.min(15,+e.target.value||.5)))}/></label>
       <label>Blink rate <b>{blink.toFixed(2)}</b><input type="range" min="0" max=".7" step=".01" value={blink} onChange={e=>{setBlink(+e.target.value);update({blinkRate:+e.target.value})}}/></label>
     </div>
     <button className="primary face-speak" disabled={!phrase.trim()} onClick={()=>play(dialogueFrames(phrase,seconds,30,blink),phrase)}><Volume2/> Speak and preview lips</button>
     <div className="face-section-label"><Eye/><b>Eye tracking</b><span>Set the gaze target</span></div>
     <div className="gaze-control"><label>Horizontal<input type="range" min="-1" max="1" step=".01" value={gaze.x} onChange={e=>setGaze({...gaze,x:+e.target.value})}/></label>
       <label>Vertical<input type="range" min="-1" max="1" step=".01" value={gaze.y} onChange={e=>setGaze({...gaze,y:+e.target.value})}/></label>
     </div>
     <button className="secondary" onClick={()=>play(Array.from({length:45},()=>({})),undefined)}>Preview eye tracking</button>
   </div>}
 </div>;
}
