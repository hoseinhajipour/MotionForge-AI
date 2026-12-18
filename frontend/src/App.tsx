import {autoRig} from "./autoRig";
import {scanFacialLandmarks,type FaceImageAsset} from "./scanFacialLandmarks";
import {FacialRetarget} from "./FacialRetarget";
import {canonicalFace,faceBonePose,faceBones,loadFaceConfig,type FaceConfig,type FacePreview} from "./facialRig";
import {prepareIK} from "./ik";
import {clone as cloneSkin} from "three/addons/utils/SkeletonUtils.js";
import { PosePanel, poseAt, type PoseKey, type Limits } from "./PosePanel";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Grid, Line, OrbitControls, useGLTF } from "@react-three/drei";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Box, Film, Cpu, Download, FolderOpen, Upload, WandSparkles, RotateCcw, Pencil, Trash2, Plus, PlayCircle,
 Grid3x3, Bone, Maximize, Minimize, Search, Layers3, SlidersHorizontal, Activity, LoaderCircle, Waypoints, Undo2, ScanFace, Smile } from "lucide-react";
import {RigManager} from "./RigManager";
import { parentMap, retarget, normalizeRigName, profileFor, type Profile } from "./rig";
import { kitchen, lounge, type Fridge, type Lounge } from "./kitchen";
import { Timeline, type TimelineSegment } from "./Timeline";
import { TrainingPage, useTraining } from "./Training";

type Character = {
  id: string;
  name: string;
  thumbnail_url?: string | null;
  manifest: {
    character_type: string;
    bone_count?: number;
    skeleton?: { bone_count: number; bone_names: string[] };
    facial_blend_shapes: string[];
    facial_bones?: string[];
    external_images?: string[];
    rig_version?: number;
    created_at?: string;
    missing_external_images?: string[];
    capabilities: Record<string, boolean>;
  };
};

type Project = {
  id: string;
  name: string;
  character_id: string;
  character_name: string;
  animation_count: number;
};

type HistoryItem = {
  id: string;
  prompt: string;
  duration: number;
  fps: number;
  emotion: string;
  style: string;
  created_at: string;
};

export type Motion = {
  fridge?: Fridge;
  lounge?: Lounge;
  id: string;
  emotion: string;
  emotion_intensity: number;
  emotion_inferred_from_prompt?: boolean;
  inferred_emotions?: string[];
  style: string;
  fps: number;
  speed?: number;
  duration: number;
  frame_count: number;
  provider: string;
  contacts?: {max_lift_m: number; limited_frames: number};
  timeline?: { pause_seconds: number; drink: number; actions?: string[]; segments?: TimelineSegment[] };
  canonical_joints: string[];
  body_rotations: number[][][];
  root_translation: number[][];
  facial_weights: number[][];
  face_channels: string[];
  available_channels: { body: boolean; facial: boolean; hands: boolean };
  warnings?: string[];
};

const API = "http://127.0.0.1:8010/api";
const QUICK_ACTIONS = [
  { label: "Idle", prompt: "Standing Idle" },
  { label: "Walk", prompt: "Normal Walk" },
  { label: "Run", prompt: "Run Forward" },
  { label: "Jump", prompt: "Jump Up" },
  { label: "Crouch idle", prompt: "Crouch Idle" },
  { label: "Crouch walk", prompt: "Crouched Walk" },
  { label: "Death", prompt: "Death From Standing Idle" },
];
async function renderCharacterThumbnail(url: string): Promise<string> {
  const gltf = await new GLTFLoader().loadAsync(url);
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(144, 144, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#252831");
  scene.add(new THREE.HemisphereLight(0xffffff, 0x44404a, 2));
  const keyLight = new THREE.DirectionalLight(0xffffff, 2.4);
  keyLight.position.set(3, 5, 4);
  scene.add(keyLight);
  scene.add(gltf.scene);

  const bounds = new THREE.Box3().setFromObject(gltf.scene);
  const size = bounds.getSize(new THREE.Vector3());
  const center = bounds.getCenter(new THREE.Vector3());
  const maxDimension = Math.max(size.x, size.y, size.z, 1);
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, maxDimension * 20);
  const distance = maxDimension * 2.1;
  camera.position.set(center.x + distance * 0.55, center.y + distance * 0.25, center.z + distance);
  camera.lookAt(center);
  renderer.render(scene, camera);

  const thumbnail = renderer.domElement.toDataURL("image/jpeg", 0.82);
  gltf.scene.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    object.geometry.dispose();
    const materials = Array.isArray(object.material) ? object.material : [object.material];
    materials.forEach((material) => {
      Object.values(material).forEach((value) => {
        if (value instanceof THREE.Texture) value.dispose();
      });
      material.dispose();
    });
  });
  renderer.dispose();
  return thumbnail;
}

function CharacterModel({ capture,profile,faceConfig,facePreview, url, motion, row, index, bonesVisible, onBones, onParents, onRigCoverage }: {
  capture?:React.MutableRefObject<((side:string)=>number[]|undefined)|null>;profile: Profile; url: string;
  faceConfig:FaceConfig;facePreview:FacePreview|null;
  motion: Motion | null;
  row?: number[][]; index: number; bonesVisible: boolean;
  onBones: (names: string[]) => void;
  onParents:(p:Record<string,string>)=>void;
  onRigCoverage: (names: string[]) => void;
}) {
  const gltf = useGLTF(url);



  const facialRestRotations = useRef(new Map<THREE.Bone, THREE.Euler>());
  const faceValues = useRef<Record<string,number>>({});
  const boneRestRotations = useRef(new Map<THREE.Bone, THREE.Quaternion>());
  const boneRestPositions = useRef(new Map<THREE.Bone, THREE.Vector3>());
  const scene=useMemo(()=>cloneSkin(gltf.scene),[gltf.scene]);
  const faceHeight=useMemo(()=>new THREE.Box3().setFromObject(scene).getSize(new THREE.Vector3()).y,[scene]);
  const invalidate = useThree(state => state.invalidate);
  useEffect(() => {invalidate();},[invalidate,row,index,bonesVisible,motion]);
  const solver=useMemo(()=>motion?prepareIK(scene,motion,profile):null,[scene,motion,profile]);
  const mappedBones=useMemo(()=>solver?.bones??[],[solver]);
  useEffect(()=>{
    if(!capture)return;
    capture.current=side=>solver?.arms.find(a=>a.side===side)?.c.getWorldPosition(new THREE.Vector3()).toArray();
    return ()=>{capture.current=null};
  },[solver,capture]);

  useEffect(() => {
    const names: string[] = [];
    facialRestRotations.current.clear();
    boneRestRotations.current.clear();
    boneRestPositions.current.clear();
    scene.traverse((object) => {
      if (object instanceof THREE.Bone) {
        names.push(object.name);
        boneRestRotations.current.set(object, object.quaternion.clone());
        boneRestPositions.current.set(object, object.position.clone());
        if (/(face|jaw|eye|eyelid|mouth|lip|brow|cheek|tongue|nose)/i.test(object.name)) {
          facialRestRotations.current.set(object, object.rotation.clone());
        }
      }
      if (object instanceof THREE.SkinnedMesh) object.frustumCulled = false;
    });
    onBones(names);
    onParents(parentMap(scene));
    return () => {
      boneRestRotations.current.forEach((v, b) => b.quaternion.copy(v));
      boneRestPositions.current.forEach((v, b) => b.position.copy(v));
    };
  }, [scene, onBones,onParents]);

  useEffect(() => {
    onRigCoverage(mappedBones.map((bone,i) => bone && motion ? motion.canonical_joints[i] : ""));
  }, [mappedBones, motion, onRigCoverage]);

  useEffect(() => {
      invalidate();
      boneRestRotations.current.forEach((rotation, bone) => bone.quaternion.copy(rotation));
      boneRestPositions.current.forEach((position, bone) => bone.position.copy(position));
  }, [motion, scene,solver,invalidate]);

  useFrame((_,dt) => {
    if(motion&&row&&motion.body_rotations.length&&motion.available_channels.body)solver?.apply(index,row);
    const raw:Record<string,number>={};
    if(motion&&motion.facial_weights.length){
      const weights=motion.facial_weights[index]??[];
      motion.face_channels.forEach((name,i)=>{const channel=canonicalFace(name);if(channel)raw[channel]=weights[i]??0;});
    }
    let gaze={x:0,y:0};
    if(facePreview&&performance.now()-facePreview.started<facePreview.frames.length*1000/facePreview.fps){
      const frame=Math.min(facePreview.frames.length-1,Math.floor((performance.now()-facePreview.started)*facePreview.fps/1000));
      Object.assign(raw,facePreview.frames[frame]);gaze=facePreview.gaze;
    }
    if(faceConfig.mirror){
      for(const [a,b] of [["mouthSmileLeft","mouthSmileRight"],["mouthFrownLeft","mouthFrownRight"],["eyeBlinkLeft","eyeBlinkRight"],["browDownLeft","browDownRight"],["eyeWideLeft","eyeWideRight"]] as const){
        const value=Math.max(raw[a]??0,raw[b]??0);raw[a]=value;raw[b]=value;
      }
    }
    const alpha=faceConfig.smoothing<=0?1:1-Math.exp(-dt/faceConfig.smoothing);
    for(const channel of new Set([...Object.keys(faceValues.current),...Object.keys(raw)])){
      faceValues.current[channel]=(faceValues.current[channel]??0)+((raw[channel]??0)-(faceValues.current[channel]??0))*alpha;
    }
    const values=new Map(Object.entries(faceValues.current).map(([k,v])=>[k,Math.max(0,Math.min(1.5,v*faceConfig.gain))]));
    scene.traverse(object=>{
      if(!(object instanceof THREE.Mesh)||!object.morphTargetDictionary||!object.morphTargetInfluences)return;
      for(const [name,index] of Object.entries(object.morphTargetDictionary)){
        if(canonicalFace(name))object.morphTargetInfluences[index]=0;
      }
      for(const [channel,target] of Object.entries(faceConfig.shapes)){
        if(!target)continue;
        const targetKey=normalizeRigName(target);
        for(const [name,morphIndex] of Object.entries(object.morphTargetDictionary)){
          if(normalizeRigName(name)===targetKey)object.morphTargetInfluences[morphIndex]=values.get(channel)??0;
        }
      }
    });
    const byName=new Map<string,THREE.Bone>();
    scene.traverse(object=>{if((object as THREE.Bone).isBone)byName.set(object.name,object as THREE.Bone);});
    for(const [name,offset] of Object.entries(faceConfig.boneOffsets??{})){
      const bone=byName.get(name),rest=bone&&boneRestPositions.current.get(bone);
      if(bone&&rest)bone.position.set(rest.x+offset.x*faceHeight,rest.y+offset.y*faceHeight,rest.z+offset.z*faceHeight);
    }
    facialRestRotations.current.forEach((rest,bone)=>{
      const local=new Map<string,number>();
      for(const [channel,target] of Object.entries(faceConfig.bones))if(target===bone.name)local.set(channel,values.get(channel)??0);
      bone.rotation.copy(faceBonePose(bone.name,rest,local,faceConfig.jawGain));
    });
    for(const side of ["left","right"] as const){
      const bone=byName.get(faceConfig.eyes[side]);if(!bone)continue;
      const x=gaze.x||(((values.get("eyeLookOutLeft")??0)+(values.get("eyeLookInRight")??0)-(values.get("eyeLookInLeft")??0)-(values.get("eyeLookOutRight")??0))*.5);
      const y=gaze.y||(((values.get("eyeLookUpLeft")??0)+(values.get("eyeLookUpRight")??0)-(values.get("eyeLookDownLeft")??0)-(values.get("eyeLookDownRight")??0))*.5);
      const rest=facialRestRotations.current.get(bone);
      if(rest){bone.rotation.y=rest.y+x*.32;bone.rotation.x=rest.x-y*.24;}
    }
  });

  const props = useMemo(()=>motion?.fridge ? kitchen(motion.fridge.scale) : null,[motion?.fridge]);
  const room = useMemo(()=>motion?.lounge ? lounge(motion.lounge) : null,[motion?.lounge]);
  useFrame(()=>{if(props && motion?.fridge) props.pose(motion.fridge.frames[index]);});
  const helper = useMemo(() => {
    const lines = new THREE.SkeletonHelper(scene);
    lines.renderOrder = 100;
    const material = lines.material as THREE.LineBasicMaterial;
    material.depthTest = false;
    material.depthWrite = false;
    material.vertexColors = false;
    material.color.set("#76f7dc");
    return lines;
  }, [scene]);
  useEffect(() => () => helper.dispose(), [helper]);
  return <><primitive object={scene} />{room && <primitive object={room} />}{props && <primitive object={props.scene} />}{bonesVisible && <primitive object={helper} />}</>;
}

function CameraFit({url, angle, reset,compare}: {url:string;angle:string;reset:number;compare:boolean}) {
  const {scene} = useGLTF(url);
  const {camera,controls,size} = useThree();
  const bounds = useMemo(()=>new THREE.Box3().setFromObject(scene),[scene]);
  useEffect(()=>{
    if (!(camera instanceof THREE.PerspectiveCamera) || !controls || !("target" in controls)) return;
    const center=bounds.getCenter(new THREE.Vector3());
    const dims=bounds.getSize(new THREE.Vector3());
    const distance=Math.max(dims.y, dims.x/Math.max(.5,camera.aspect),dims.z)*.65 / Math.tan(camera.fov*Math.PI/360);
    const dir = angle==="Kitchen" ? [-1,.13,-.27] : angle==="Side" ? [1,0,0] : angle==="Front" ? [0,0,1] : [.42,.17,1];
    if(angle==="Kitchen") center.z+=.28;
    if(angle==="Lounge") {
      dir.splice(0,3,-1,.21,.38);
      center.z+=.61;
    }
    camera.position.copy(center).addScaledVector(new THREE.Vector3(...dir).normalize(),distance*(compare?1.65:angle==="Lounge"?1.55:1));
    (controls.target as THREE.Vector3).copy(center);
    camera.lookAt(center);
    (controls as unknown as {update:()=>void}).update();
  },[bounds,camera,controls,angle,reset,size.width,size.height,compare]);
  return null;
}

function CharacterFloorGrid({ url, onFloor }: { url: string; onFloor: (y: number) => void }) {
  const { scene } = useGLTF(url);
  const floorY = useMemo(() => {
    scene.updateMatrixWorld(true);
    const characterBounds = new THREE.Box3();
    scene.traverse((object) => {
      if (!(object instanceof THREE.SkinnedMesh)) return;
      object.computeBoundingBox();
      if (object.boundingBox && !object.boundingBox.isEmpty()) {
        characterBounds.union(object.boundingBox.clone().applyMatrix4(object.matrixWorld));
      }
    });
    return characterBounds.isEmpty() ? 0 : characterBounds.min.y;
  }, [scene]);
  useEffect(() => { onFloor(floorY); }, [floorY, onFloor]);

  return <Grid position={[0, floorY, 0]} args={[20, 20]} cellSize={0.35} sectionSize={1.75} cellColor="#516074" sectionColor="#64758c" sectionThickness={1} fadeDistance={9} fadeStrength={1.5} />;
}

type PathPoint = { x: number; z: number };

function PathEditor({ points, floorY, active, closed, onAdd }: {
  points: PathPoint[]; floorY: number; active: boolean; closed: boolean;
  onAdd: (point: PathPoint) => void;
}) {
  const linePoints = useMemo(
    () => points.map((point) => [point.x, floorY + 0.02, point.z] as [number, number, number]),
    [points, floorY],
  );
  const looped = closed && linePoints.length > 2 ? [...linePoints, linePoints[0]] : linePoints;
  return <>
    {active && <mesh rotation-x={-Math.PI / 2} position-y={floorY}
      onPointerDown={(event) => { event.stopPropagation(); onAdd({ x: event.point.x, z: event.point.z }); }}>
      <planeGeometry args={[80, 80]} />
      <meshBasicMaterial transparent opacity={0} depthWrite={false} />
    </mesh>}
    {looped.length > 1 && <Line points={looped} color="#56dfbf" lineWidth={2.5} />}
    {linePoints.map((point, index) => <mesh key={index} position={point}>
      <sphereGeometry args={[index === 0 ? 0.055 : 0.04, 12, 12]} />
      <meshBasicMaterial color={index === 0 ? "#ffba76" : "#56dfbf"} />
    </mesh>)}
  </>;
}

const ignoreRig=()=>{};
const beforeProfile:Profile={manual:{},align:true,scale:1,feet:false,hands:false,twist:false};
function App() {
  const capture=useRef<((side:string)=>number[]|undefined)|null>(null);
  const [comparison,compareWith]=useState("");
  const [characters, setCharacters] = useState<Character[]>([]);
  const [character, setCharacter] = useState<Character | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [deletingAnimationId, setDeletingAnimationId] = useState<string | null>(null);
  const [motion, setMotion] = useState<Motion | null>(null);
  const [facePreview,setFacePreviewState]=useState<FacePreview|null>(null);
  const [faceWizard,setFaceWizard]=useState<{id:string;step:0|1|2;preparing?:boolean;scanDetected?:number;scanConfidence?:number}|null>(null);
  const [playing, setPlaying] = useState(false);
  const [prompt, updatePrompt] = useState("");
  const promptChanged = useRef(false);
  const [pinned,pin]=useState<{id:string;source_name:string}|null>(null);
  function setPrompt(value:string) {promptChanged.current=true;pin(null);updatePrompt(value);}
  const [targetId,setTargetId]=useState("");
  const [parents,setParents]=useState<Record<string,string>>({});
  useEffect(()=>setTargetId(""),[character?.id]);
  const targetCharacter=characters.find(c=>c.id===targetId)??character;
  const rigId=targetCharacter?.id??"";
  const [boneNames, setBoneNames] = useState<string[]>([]);
  const [rigNames, setRigNames] = useState<string[]>([]);
  const modelFaceBones=useMemo(()=>faceBones([
    ...boneNames,...(targetCharacter?.manifest.facial_bones??[]),
    ...(targetCharacter?.manifest.skeleton?.bone_names??[]),
  ]),[boneNames,targetCharacter?.id,targetCharacter?.manifest]);
  const modelFaceShapes=targetCharacter?.manifest.facial_blend_shapes??[];
  const [faceDraft,setFaceDraft]=useState<{id:string;value:FaceConfig}|null>(null);
  const faceConfig=useMemo(()=>faceDraft?.id===rigId?faceDraft.value:loadFaceConfig(rigId,modelFaceBones,modelFaceShapes),[faceDraft,rigId,modelFaceBones,modelFaceShapes]);
  function updateFaceConfig(value:FaceConfig){
    if(!rigId)return;
    try{localStorage.setItem("motionforge.face.v1."+rigId,JSON.stringify(value));}catch{}
    setFaceDraft({id:rigId,value});
  }
  const compare=!!comparison&&!!motion&&!motion.fridge&&!motion.lounge&&(comparison==="before"||characters.some(c=>c.id===comparison));
  const compareProfile=useMemo(()=>comparison==="before"?beforeProfile:profileFor(comparison),[comparison]);
  const targetPicker=<><label htmlFor="rig-target">Preview &amp; export on</label>
    <select id="rig-target" value={rigId} onChange={e=>setTargetId(e.target.value)}>
      {characters.map(c=><option key={c.id} value={c.id}>{c.name}{c.id===character?.id?" · source":""}</option>)}
    </select>
    <label htmlFor="compare-rig">Compare on left</label>
    <select id="compare-rig" value={comparison} disabled={!motion||!!motion.fridge||!!motion.lounge} onChange={e=>compareWith(e.target.value)}>
      <option value="">Off</option>
      <option value="before">Same rig · IK off</option>
      {characters.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}
    </select>
    {compare&&<small>Left · reference / Right · export target</small>}
    {rigId!==character?.id&&<small>History stays with the source character.</small>}</>;
  const [rigDraft,setRigDraft]=useState<{id:string;value:Profile}|null>(null);
  const rigProfile=useMemo(()=>rigDraft?.id===rigId?rigDraft.value:profileFor(rigId),[rigDraft,rigId]);
  const baseline=useMemo(()=>({...rigProfile,feet:false,hands:false,twist:false}),[rigProfile]);
  const mappedJointCount = rigNames.filter(Boolean).length;
  const [bonesVisible, showBones] = useState(false);
  const [constraints, setConstraints] = useState(true);
  const [limits, setLimits] = useState<Limits>({});
  const [draft, setDraft] = useState<{id: string; keys: PoseKey[]}>({id:"", keys:[]});
  const keys = draft.id === motion?.id ? draft.keys : [];
  useEffect(() => {
    fetch(API + "/rig/limits").then(r => {
      if (!r.ok) throw Error();
      return r.json();
    }).then(setLimits).catch(() => setStatus("Rig limits unavailable. Reload after starting the API."));
  }, []);
  const [status, setStatus] = useState("Ready");
  const [statusKind, setStatusKind] = useState<"info" | "success" | "error">("info");
  const training = useTraining(setStatus,setStatusKind);
  const {trainingStatus} = training;
  const [trainPage, setTrainPage] = useState(location.hash==="#/training");
  const [tab,setTab] = useState("Create");
  const [query,setQuery] = useState("");
  const [loop,setLoop] = useState(true);
  const [grid,setGrid] = useState(true);
  const [focus,setFocus] = useState(false);
  const [view,setView] = useState("Perspective");
  const [reset,resetCamera] = useState(0);
  const [path,setPath] = useState<PathPoint[]>([]);
  const [pathClosed,setPathClosed] = useState(false);
  const [pathMode,setPathMode] = useState(false);
  const [floorY,setFloorY] = useState(0);
  const [segments,setSegments] = useState<TimelineSegment[]>([]);
  const [exporting,setExporting] = useState(false);
  const [format,setFormat] = useState<"glb"|"fbx">("glb");
  const [isGenerating, setIsGenerating] = useState(false);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [duration, setDuration] = useState(4);
  const [fps, setFps] = useState(30);
  const [motionSpeed, setMotionSpeed] = useState(1);
  const [emotion, setEmotion] = useState("Neutral");
  const [emotionIntensity, setEmotionIntensity] = useState(95);
  const [style,setStyle] = useState("realistic");
  function restoreExpression(saved:Motion) {
    setEmotion(saved.emotion || "Neutral");
    setEmotionIntensity(Math.round((saved.emotion_intensity ?? 1)*100));
    setStyle(saved.style || "realistic");
  }
  const [bodyEnabled, setBodyEnabled] = useState(true);
  const [faceEnabled, setFaceEnabled] = useState(true);
  const [handsEnabled, setHandsEnabled] = useState(true);
  const [rootMotion, setRootMotion] = useState(false);
  const [engine,setEngine] = useState("gen5");
  const gen2 = engine==="gen3" || engine==="gen4" || engine==="gen5";
  const useNeural = engine==="neural";
  const [seamlessLoop, setSeamlessLoop] = useState(false);
  const seed = 42;
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const pendingThumbnails = useRef(new Set<string>());
  async function createThumbnail(model: Character) {
    if (model.thumbnail_url || pendingThumbnails.current.has(model.id)) return;
    pendingThumbnails.current.add(model.id);
    try {
      const dataUrl = await renderCharacterThumbnail(`${API}/characters/${model.id}/model.glb`);
      const response = await fetch(`${API}/characters/${model.id}/thumbnail`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data_url: dataUrl }),
      });
      if (!response.ok) throw new Error(`Thumbnail save failed (${response.status}): ${await response.text()}`);
      setCharacters((previous) => previous.map((item) => item.id === model.id
        ? { ...item, thumbnail_url: `${API}/characters/${model.id}/thumbnail?v=${Date.now()}` }
        : item));
    } catch (error) {
      setStatus(error instanceof Error ? `Thumbnail failed: ${error.message}` : "Thumbnail generation failed.");
      setStatusKind("error");
    } finally {
      pendingThumbnails.current.delete(model.id);
    }
  }

  async function refreshProjects() {
    const response = await fetch(`${API}/projects`);
    if (!response.ok) throw new Error(`Project list failed (${response.status})`);
    const data = await response.json();
    setProjects(data.projects);
    return data.projects as Project[];
  }

  async function refreshHistory(projectId: string) {
    const response = await fetch(`${API}/projects/${projectId}/animations`);
    if (!response.ok) throw new Error(`Project history failed (${response.status}): ${await response.text()}`);
    const data = await response.json();
    setHistory(data.animations);
    return data.animations as HistoryItem[];
  }

  async function prepareUnriggedModel(model:Character){
    setTargetId("");
    setCharacter(model);
    setFaceWizard({id:model.id,step:0,preparing:true});
    setTab("Face");
    setStatus("Building the body rig and detecting facial controls…");
    setStatusKind("info");
    try{
      const source=await fetch(API+"/characters/"+model.id+"/model.glb",{cache:"no-store"});
      if(!source.ok)throw Error("Could not read the selected character.");
      const raw=await source.arrayBuffer();
      const faceAssets:FaceImageAsset[]=[];
      for(const path of model.manifest.external_images??[]){
        const segments=path.replace(/\\/g,"/").split("/").filter(Boolean);
        if(segments.includes(".."))continue;
        const asset=await fetch(`${API}/characters/${model.id}/${segments.map(encodeURIComponent).join("/")}`);
        if(asset.ok)faceAssets.push({name:segments.join("/"),blob:await asset.blob()});
      }
      let scan:Awaited<ReturnType<typeof scanFacialLandmarks>>|undefined;
      try{scan=await scanFacialLandmarks(raw,faceAssets)}catch{scan=undefined}
      const rigged=autoRig(raw,scan);
      if(rigged===raw)throw Error("The selected character is not an unskinned GLB mesh.");
      const form=new FormData();
      form.append("file",new File([rigged],model.name,{type:"model/gltf-binary"}));
      const response=await fetch(API+"/characters/"+model.id+"/model",{method:"PUT",body:form});
      if(!response.ok)throw Error((await response.text()).slice(0,400));
      const manifest=await response.json();
      const updated={...model,manifest};
      setCharacters(current=>current.map(item=>item.id===model.id?updated:item));
      setCharacter(updated);
      setFaceDraft(null);
      setFaceWizard({id:model.id,step:0,scanDetected:scan?.detected??0,scanConfidence:scan?.confidence??0});
      setProject(current=>current?.character_id===model.id?{...current,name:model.name}:current);
      await refreshProjects();
      void createThumbnail(updated);
      setStatus("Body rig created. Facial controls were detected automatically.");
      setStatusKind("success");
    }catch(error){
      setFaceWizard(null);
      setStatus(error instanceof Error?error.message:"Automatic rigging failed.");
      setStatusKind("error");
    }
  }

  function selectModel(model: Character) {
    if(!model.manifest.skeleton?.bone_count&&!(model.manifest.bone_count??0)){
      void prepareUnriggedModel(model);
      return;
    }
    setFaceWizard(null);
    setCharacter(model);
    setMotion(null);
    setPlaying(false);
    setCurrentFrame(0);
    const associatedProject = projects.find((item) => item.character_id === model.id);
    setProject(associatedProject ?? null);
    void createThumbnail(model);
  }

  function selectProject(selectedProject: Project) {
    setProject(selectedProject);
    const model=characters.find((item) => item.id === selectedProject.character_id) ?? null;
    if(model&&!model.manifest.skeleton?.bone_count&&!(model.manifest.bone_count??0)){
      void prepareUnriggedModel(model);
    }else{
      setFaceWizard(null);
      setCharacter(model);
    }
    setMotion(null);
    setPlaying(false);
    setCurrentFrame(0);
  }

  async function loadHistoryItem(item: HistoryItem, autoplay=true) {
    setPlaying(false);
    setStatus("Loading saved animation...");
    setStatusKind("info");
    try {
      const response = await fetch(`${API}/animations/${item.id}`);
      if (!response.ok) throw new Error(`Animation load failed (${response.status}): ${await response.text()}`);
      const savedMotion = await response.json() as Motion;
      setMotion(savedMotion);
      setSegments(savedMotion.timeline?.segments?.map(segment => ({
        start: segment.start,
        end: segment.end,
        prompt: segment.prompt,
      })) ?? []);
      restoreExpression(savedMotion);
      setTab(current=>current==="Rig Manager"?current:"Create");
      setPrompt(item.prompt);
      setCurrentFrame(0);
      setPlaying(autoplay);
      setStatus("Animation loaded");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not load saved animation.");
      setStatusKind("error");
    }
  }

  async function deleteHistoryItem(item: HistoryItem) {
    if (!project || deletingAnimationId) return;
    if (!window.confirm(`انیمیشن «${item.prompt}» برای همیشه از تاریخچه حذف شود؟`)) return;

    const projectId = project.id;
    setDeletingAnimationId(item.id);
    try {
      const response = await fetch(`${API}/animations/${item.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error(`Animation deletion failed (${response.status}): ${await response.text()}`);

      setHistory((previous) => previous.filter((entry) => entry.id !== item.id));
      setProjects((previous) => previous.map((entry) => entry.id === projectId
        ? { ...entry, animation_count: Math.max(0, entry.animation_count - 1) }
        : entry));
      setProject((current) => current?.id === projectId
        ? { ...current, animation_count: Math.max(0, current.animation_count - 1) }
        : current);
      if (motion?.id === item.id) {
        setMotion(null);
        setPlaying(false);
        setCurrentFrame(0);
        setDraft((current) => current.id === item.id ? { id: "", keys: [] } : current);
      }
      setStatus("Animation deleted from history.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Animation deletion failed.");
      setStatusKind("error");
    } finally {
      setDeletingAnimationId(null);
    }
  }

  useEffect(() => {
    async function initializeWorkspace() {
      try {
        const [charactersResponse, projectsResponse] = await Promise.all([
          fetch(`${API}/characters`),
          fetch(`${API}/projects`),
        ]);
        if (!charactersResponse.ok || !projectsResponse.ok) throw new Error("Could not load models and projects.");
        const characterData = await charactersResponse.json();
        const projectData = await projectsResponse.json();
        const modelList = characterData.characters as Character[];
        const projectList = projectData.projects as Project[];
        setCharacters(modelList);
        setProjects(projectList);
        if (projectList.length) {
          setProject(projectList[0]);
          const initial=modelList.find((item) => item.id === projectList[0].character_id) ?? null;
          setCharacter(initial);
          if(initial&&!initial.manifest.skeleton?.bone_count&&!(initial.manifest.bone_count??0)){
            void prepareUnriggedModel(initial);
          }
        }
        for (const model of modelList) {
          if (!model.thumbnail_url) await createThumbnail(model);
        }
      } catch (error) {
        setStatus(error instanceof Error ? `Workspace load failed: ${error.message}` : "Workspace load failed.");
        setStatusKind("error");
      }
    }
    void initializeWorkspace();
  }, []);

  useEffect(() => {
    setQuery("");
    if (!project) {
      setHistory([]);
      return;
    }
    let active = true;
    fetch(`${API}/projects/${project.id}/animations`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Project history failed (${response.status}): ${await response.text()}`);
        return response.json();
      })
      .then(async data => {
        if (!active) return;
        setHistory(data.animations);
        const first=data.animations[0];
        if (!first) return;
        const response=await fetch(API+"/animations/"+first.id);
        if (!response.ok) return;
        const latest=await response.json();
        if (active) {
          setMotion(current => current ?? latest);
          if (!promptChanged.current) {
            updatePrompt(first.prompt);
            restoreExpression(latest);
          }
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setStatus(error instanceof Error ? error.message : "Project history could not be loaded.");
          setStatusKind("error");
        }
      });
    return () => { active = false; };
  }, [project?.id]);

  useEffect(() => {
    if (!motion || !playing) return;
    const start = performance.now();
    const initial = currentFrame;
    let id = 0;
    function tick(now: number) {
      const elapsed = Math.max(0, now - start);
      const next = initial + Math.floor(elapsed * motion!.fps * (motion!.speed ?? 1) / 1000);
      if(!loop && next >= motion!.frame_count) {
        setCurrentFrame(motion!.frame_count - 1);
        setPlaying(false);
        return;
      }
      setCurrentFrame(next % motion!.frame_count);
      id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [motion, playing, loop]);

  function toggle() {
    if (!motion) return;
    if (!playing && currentFrame >= motion.frame_count-1) setCurrentFrame(0);
    setPlaying(v=>!v);
  }

  useEffect(()=>{
    const route=()=>{
      setTrainPage(location.hash==="#/training");
      setPlaying(false);
      setFocus(false);
    };
    window.addEventListener("hashchange",route);
    return ()=>window.removeEventListener("hashchange",route);
  },[]);

  useEffect(()=>{
    function key(e:KeyboardEvent) {
      if (trainPage || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key==="Escape") setFocus(false);
      if ((e.target as HTMLElement)?.closest("input,textarea,select,button,summary,[contenteditable]") || !motion) return;
      if (e.code==="Space") { e.preventDefault(); toggle(); }
      if (e.key==="ArrowLeft") seek(Math.max(0,currentFrame-1));
      if (e.key==="ArrowRight") seek(Math.min(motion.frame_count-1,currentFrame+1));
    }
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  },[trainPage,motion,playing,currentFrame]);

  async function download() {
    if(!motion || !glbUrl || keys.length) return;
    setExporting(true);
    setStatus(format==="fbx" ? "Preparing FBX with local Blender…" : "Baking animation tracks…");
    setStatusKind("info");
    try {
      const {exportMotion}=await import("./exportMotion");
      const tracks=await exportMotion(glbUrl,motion,format,API,rigProfile,faceConfig);
      setStatus(format==="glb" ? "Animated GLB ready · "+tracks+" tracks" : "Animated FBX ready");
      setStatusKind("success");
    } catch (e) {
      setStatus(String(e));
      setStatusKind("error");
    } finally {setExporting(false);}
  }


  function seek(frame: number) {
    setPlaying(false);
    setCurrentFrame(frame);
  }

  async function savePose() {
    if (!motion || !project || !keys.length) return;
    setIsGenerating(true);
    setPlaying(false);
    try {
      const response = await fetch(API + "/animations/" + motion.id + "/pose", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({keys, constraints}),
      });
      if (!response.ok) throw Error(await response.text());
      const copy = await response.json() as Motion;
      setMotion(copy);
      setProjects(list=>list.map(p=>p.id===project.id ? {...p, animation_count:p.animation_count+1} : p));
      setDraft({id:copy.id, keys:[]});
      setStatus("Saved pose edits as a new animation.");
      setStatusKind("success");
      await refreshHistory(project.id);
    } catch (e) {
      setStatus(String(e));
      setStatusKind("error");
    } finally { setIsGenerating(false); }
  }

  async function upload(event: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    const file = files.find((item) => item.name.toLowerCase().endsWith(".glb"));
    if (!file) return;
    setStatus("Importing character...");
    setStatusKind("info");
    const form = new FormData();
    
    files.filter((item) => item !== file).forEach((asset) => {
      form.append("assets", asset, asset.webkitRelativePath || asset.name);
    });
    try {
      const raw=await file.arrayBuffer()
      const faceAssets=files.filter(item=>item!==file).map(item=>({name:item.webkitRelativePath||item.name,blob:item}));
      let scan:Awaited<ReturnType<typeof scanFacialLandmarks>>|undefined;
      try{scan=await scanFacialLandmarks(raw,faceAssets)}catch{scan=undefined}
      const rigged=autoRig(raw,scan)
      form.append("file",rigged===raw?file:new File([rigged],file.name,{type:"model/gltf-binary"}))
      const response = await fetch(`${API}/characters/import`, { method: "POST", body: form });
      if (!response.ok) throw new Error(`Import failed (${response.status}): ${await response.text()}`);
      const manifest = await response.json();
      const item: Character = { id: manifest.id, name: manifest.name, manifest };
      setCharacters((previous) => [item, ...previous]);
      setCharacter(item);
      setMotion(null);
      setPlaying(false);
      const projectList = await refreshProjects();
      const newProject = projectList.find((entry) => entry.id === manifest.default_project_id) ??
        projectList.find((entry) => entry.character_id === item.id);
      setProject(newProject ?? null);
      void createThumbnail(item);
      setStatus(`${file.name} imported${raw===rigged?"":" with automatic body rig"}. Creating model thumbnail...`);
      setStatusKind("success");
      if(rigged!==raw){setTab("Face");setFaceWizard({id:item.id,step:0,scanDetected:scan?.detected??0,scanConfidence:scan?.confidence??0});}
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Character import failed.");
      setStatusKind("error");
    }
  }

  async function renameModel(model: Character) {
    const name = window.prompt("نام جدید مدل را وارد کنید:", model.name)?.trim();
    if (!name || name === model.name) return;
    try {
      const response = await fetch(`${API}/characters/${model.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      if (!response.ok) throw new Error(`Rename failed (${response.status}): ${await response.text()}`);
      setCharacters((previous) => previous.map((item) => item.id === model.id ? { ...item, name } : item));
      setCharacter((current) => current?.id === model.id ? { ...current, name } : current);
      const projectList = await refreshProjects();
      if (project?.character_id === model.id) {
        setProjects(projectList);
        setProject(projectList.find((item) => item.id === project.id) ?? null);
      }
      setStatus("Model renamed.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Model rename failed.");
      setStatusKind("error");
    }
  }

  async function deleteModel(model: Character) {
    if (!window.confirm(`مدل «${model.name}» و تمام پروژه‌ها و تاریخچه‌های وابسته حذف شوند؟`)) return;
    try {
      const response = await fetch(`${API}/characters/${model.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error(`Delete failed (${response.status}): ${await response.text()}`);
      const remainingModels = characters.filter((item) => item.id !== model.id);
      const remainingProjects = (await refreshProjects()).filter((item) => item.character_id !== model.id);
      setCharacters(remainingModels);
      if (character?.id === model.id) {
        const nextProject = remainingProjects[0] ?? null;
        setProject(nextProject);
        setCharacter(remainingModels.find((item) => item.id === nextProject?.character_id) ?? null);
        setMotion(null);
        setPlaying(false);
      }
      setStatus("Model and its projects/history were deleted.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Model deletion failed.");
      setStatusKind("error");
    }
  }

  async function createProject() {
    const name = newProjectName.trim();
    if (!character) {
      setStatus("Select a model before creating a project.");
      setStatusKind("error");
      return;
    }
    if (!name) {
      setStatus("Enter a project name.");
      setStatusKind("error");
      return;
    }
    try {
      const response = await fetch(`${API}/projects`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, character_id: character.id }),
      });
      if (!response.ok) throw new Error(`Project creation failed (${response.status}): ${await response.text()}`);
      const created = await response.json() as Project;
      const projectList = await refreshProjects();
      setProject(projectList.find((item) => item.id === created.id) ?? created);
      setCreatingProject(false);
      setNewProjectName("");
      setMotion(null);
      setPlaying(false);
      setStatus("Project created.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Project creation failed.");
      setStatusKind("error");
    }
  }

  async function renameProject(item: Project) {
    const name = window.prompt("نام جدید پروژه را وارد کنید:", item.name)?.trim();
    if (!name || name === item.name) return;
    try {
      const response = await fetch(`${API}/projects/${item.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      if (!response.ok) throw new Error(`Project rename failed (${response.status}): ${await response.text()}`);
      setProjects((previous) => previous.map((projectItem) => projectItem.id === item.id ? { ...projectItem, name } : projectItem));
      setProject((current) => current?.id === item.id ? { ...current, name } : current);
      setStatus("Project renamed.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Project rename failed.");
      setStatusKind("error");
    }
  }

  async function deleteProject(item: Project) {
    if (!window.confirm(`پروژهٔ «${item.name}» و ${item.animation_count} انیمیشن ذخیره‌شدهٔ آن حذف شوند؟ مدل باقی می‌ماند.`)) return;
    try {
      const response = await fetch(`${API}/projects/${item.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error(`Project deletion failed (${response.status}): ${await response.text()}`);
      const projectList = await refreshProjects();
      if (project?.id === item.id) {
        const nextProject = projectList.find((entry) => entry.character_id === item.character_id) ?? null;
        setProject(nextProject);
        setMotion(null);
        setPlaying(false);
      }
      setStatus("Project and its saved animation history were deleted.");
      setStatusKind("success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Project deletion failed.");
      setStatusKind("error");
    }
  }

  async function generate(bind = false) {
    if (!character) {
      setStatus("Import or select a character before generating.");
      setStatusKind("error");
      return;
    }
    if (!project || project.character_id !== character.id) {
      setStatus("Select or create a project for this model before generating.");
      setStatusKind("error");
      return;
    }
    if (!bind && !prompt.trim() && !segments.some(item => item.prompt.trim())) {
      setStatus("Enter a motion prompt or add a timeline segment before generating.");
      setStatusKind("error");
      return;
    }
    const facialRequested = !bind && faceEnabled && canAnimateFace;
    if (!bind && !bodyEnabled && !facialRequested) {
      setStatus("Enable body animation or select a character with facial controls.");
      setStatusKind("error");
      return;
    }

    setIsGenerating(true);
    setPlaying(false);
    const source = !bind && bodyEnabled && gen2 ? engine : trainingStatus?.dataset_count
      ? "personal motion library"
      : "procedural motion";
    setStatus(`Generating with ${source}...`);
    setStatusKind("info");
    const activeSegments = bind ? [] : segments.filter(item => item.prompt.trim() && item.end > item.start);
    const activePath = !bind && path.length > 1 ? path : [];
    const requestDuration = activeSegments.length
      ? Math.max(duration, ...activeSegments.map(item => item.end))
      : duration;
    try {
      const response = await fetch(`${API}/animations/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          character_id: character.id,
          project_id: project.id,
          prompt: bind ? "Bind pose" : activeSegments.length ? activeSegments[0].prompt : pinned ? prompt : prompt.trim(),
          clip_id: !bind && bodyEnabled && engine==='library' && !activeSegments.length ? pinned?.id : undefined,
          bind_pose: bind, constraints,
          duration: requestDuration,
          fps,
          speed: bind ? 1 : motionSpeed,
          emotion,
          emotion_intensity: emotionIntensity / 100,
          style,
          body_animation: bind || bodyEnabled,
          facial_animation: facialRequested,
          hand_animation: handsEnabled,
          root_motion: rootMotion,
          gen2: !bind && bodyEnabled && gen2 ? engine : null,
          use_neural_model: Boolean(bodyEnabled && trainingStatus?.model_ready && useNeural),
          seamless_loop: seamlessLoop,
          seed,
          path: activePath.length > 1 ? activePath : undefined,
          path_closed: pathClosed,
          segments: activeSegments.length ? activeSegments : undefined,
        }),
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(`Server returned ${response.status}: ${detail}`);
      }

      const generated = await response.json() as Motion;
      setMotion(generated);
      setCurrentFrame(0);
      setPlaying(!bind);
      const activeChannels=[generated.available_channels.body?"body":null,generated.available_channels.facial?"face":null].filter(Boolean).join(" and ");
      const inferredMood=generated.emotion_inferred_from_prompt
        ? `Prompt mood “${generated.inferred_emotions?.join(", ")||generated.emotion}” applied to ${activeChannels||"animation"}. `
        : "";
      setStatus(`${inferredMood}${generated.warnings?.[0] ?? `Generated ${generated.frame_count} frames (${generated.provider}).`}`);
      setStatusKind("success");
      setProjects((previous) => previous.map((item) => item.id === project.id
        ? { ...item, animation_count: item.animation_count + 1 }
        : item));
      void refreshHistory(project.id).catch((error: unknown) => {
        setStatus(error instanceof Error ? `Generated, but history refresh failed: ${error.message}` : "Generated, but history refresh failed.");
        setStatusKind("error");
      });
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Animation request failed.");
      setStatusKind("error");
    } finally {
      setIsGenerating(false);
    }
  }

  const glbUrl = rigId ? `${API}/characters/${rigId}/model.glb?v=${encodeURIComponent(String(targetCharacter?.manifest.rig_version??targetCharacter?.manifest.created_at??""))}` : null;
  const facialBoneCount = character?.manifest.facial_bones?.filter((name) => /(jaw|mandible|mouth|lip|brow|cheek|tongue)/i.test(name)).length ?? 0;
  const canAnimateFace = Boolean(
    character?.manifest.facial_blend_shapes.length ||
    facialBoneCount,
  );
  const row = motion ? poseAt(motion, currentFrame, keys, limits) : undefined;
  const historyPanel = useMemo(() => (
        <section className="history-panel">
          <div className="panel-heading">Animation history <span>{history.length}</span></div>
          <label className="search"><Search/><input placeholder="Search history" value={query} aria-label="Search history" onChange={e=>setQuery(e.target.value)}/></label>
          {!history.length && <small>Saved animations appear here.</small>}
          {history.length>0 && !history.some(item=>item.prompt.toLowerCase().includes(query.toLowerCase())) && <small>No matching animations.</small>}
          {history.filter(item=>item.prompt.toLowerCase().includes(query.toLowerCase())).map(item=>
            <div key={item.id} className="history-item-row">
              <button className="history-item" aria-pressed={motion?.id===item.id}
                onClick={()=>void loadHistoryItem(item)} title={item.prompt} disabled={isGenerating || deletingAnimationId !== null}>
                <PlayCircle/><span><b dir="auto">{item.prompt}</b><small>{item.duration.toFixed(2)}s · {item.fps} FPS</small><small>{item.emotion} · {item.style}</small></span>
              </button>
              <button className="history-delete" aria-label={`Delete animation: ${item.prompt}`} title="Delete animation"
                onClick={()=>void deleteHistoryItem(item)} disabled={isGenerating || deletingAnimationId !== null}>
                <Trash2/>
              </button>
            </div>)}
        </section>
  ), [history, query, motion?.id, isGenerating, deletingAnimationId, project?.id]);
  const providerName = !motion && gen2 ? "Gen "+engine.slice(-1) : motion?.provider==="gen5" ? "Gen 5" : motion?.provider==="gen4" ? "Gen 4" : motion?.provider==="gen3" ? "Gen 3" : motion?.provider==="gen2" ? "Gen 2 · Text only"
    : motion?.provider==="gen2-guided" ? "Gen 2 · Guided"
    : motion?.provider === "pose-editor" ? "Edited animation"
    : motion?.provider === "bind-pose" ? "Bind pose"
    : motion?.provider === "local-sequence"
    ? motion.timeline?.actions?.join(" → ") ?? "Stand → Sit → Drink"
    : motion?.provider === "local-neural"
    ? "Personal Local Neural Model"
    : motion?.provider === "local-library"
      ? "Personal Motion Library"
      : !motion && trainingStatus?.dataset_count
        ? "Personal Motion Library"
        : "Procedural Animation";
  const providerNote = !motion && gen2 ? "Local model" : motion?.timeline?.actions
    ? `${motion.timeline.actions.length} clips · ${motion.duration.toFixed(2)}s`
    : motion?.timeline
    ? `Seated pause ${motion.timeline.pause_seconds}s · Drink at ${(motion.timeline.drink / motion.fps).toFixed(2)}s · Total ${motion.duration.toFixed(2)}s`
    : motion?.provider === "local-neural"
    ? "Trained locally · no cloud"
    : motion?.provider === "local-library" || (!motion && trainingStatus?.dataset_count)
      ? "Imported FBX clips · local"
      : "Implemented · deterministic";

  return (
    <div className="app">
      <header className="top">
        <div className="brand"><svg aria-hidden="true" width="32" height="32" viewBox="0 0 32 32" fill="none">
          <path d="M2 25 10 7h6L8 25zM12 25 20 7h6l-8 18zm10 0 5-11 4 11z" fill="currentColor"/></svg>
          MotionForge<span>AI</span>
        </div>
        <nav><a href="#/studio" aria-current={!trainPage?"page":undefined}><Film/>Animation studio</a>
        <a href="#/training" aria-current={trainPage?"page":undefined}><Cpu/>AI training</a></nav>
        <div className="top-actions">
          <span className="chip"><i className={trainingStatus?.gen5?.ready || trainingStatus?.gen4?.ready || trainingStatus?.gen3?.ready?"online":""}/>{trainingStatus?.gen5?.ready || trainingStatus?.gen4?.ready || trainingStatus?.gen3?.ready?"Model ready":trainingStatus?.status??"Connecting"}</span>
          {!trainPage && <div className="export-actions">
            <select aria-label="Export format" value={format} disabled={exporting}
              onChange={event=>setFormat(event.target.value==="fbx"?"fbx":"glb")}>
              <option value="glb">GLB</option>
              <option value="fbx" disabled={!trainingStatus?.blender_available}>
                {trainingStatus?.blender_available?"FBX":"FBX · requires Blender"}
              </option>
            </select>
            <button className="primary" disabled={!motion || exporting || isGenerating || !!keys.length || (format==="fbx" && !trainingStatus?.blender_available)}
              title={keys.length?"Save your pose edits first":"Download the current animation"} onClick={download}>
              {exporting?<LoaderCircle className="spin"/>:<Download/>}{exporting?"Exporting…":"Export "+format.toUpperCase()}</button>
          </div>}
        </div>
      </header>
      {trainPage ? <TrainingPage tools={training} tryClip={clip=>{
        setPrompt(clip.label);pin(clip);setEngine("library");setBodyEnabled(true);setTab("Create");
        setStatus("Clip label added to the motion prompt");setStatusKind("info");location.hash="/studio";
      }}/> : <div className={focus?"workspace focus":"workspace"}>
      <aside className="left-panel">
        <div className="panel-heading"><span>Characters</span></div>
        <label className="upload">
          <Upload size={16} /> Import character · Auto-rig
          <input type="file" accept=".glb,.png,.jpg,.jpeg,.webp,.ktx2,.bin" multiple onChange={upload} />
        </label>
        <div className="character-list">
          {characters.map((item) => (
            <div key={item.id} className={character?.id === item.id ? "character-card selected" : "character-card"}>
              <button className="character-select" onClick={() => selectModel(item)} title={`Select ${item.name}`}>
                <div className="character-thumb">
                  {item.thumbnail_url ? <img src={new URL(item.thumbnail_url,API).href} alt={`${item.name} preview`} /> : <Box />}
                </div>
                <div className="character-info">
                  <b>{item.name}</b>
                  <span>{item.manifest.skeleton?.bone_count ? (item.manifest.facial_blend_shapes.length || item.manifest.facial_bones?.some((name) => /(jaw|mandible|mouth|lip|brow|cheek|tongue)/i.test(name)) ? "fully rigged" : "body rigged") : "unrigged"}</span>
                </div>
              </button>
              <div className="item-actions">
                <button title="Rename model" aria-label={`Rename ${item.name}`} onClick={() => void renameModel(item)}><Pencil size={13} /></button>
                <button title="Delete model" aria-label={`Delete ${item.name}`} onClick={() => void deleteModel(item)}><Trash2 size={13} /></button>
              </div>
            </div>
          ))}
        </div>
        <div className="project-heading">
          <div className="panel-heading">Projects</div>
          <button title="Create project for selected model" aria-label="Create project" disabled={!character} onClick={() => {
            setCreatingProject((value) => !value);
            setNewProjectName(character ? `${character.name.replace(/\.[^.]+$/, "")} project` : "");
          }}><Plus size={15} /></button>
        </div>
        {creatingProject && (
          <div className="new-project-form">
            <input aria-label="New project name" value={newProjectName} onChange={(event) => setNewProjectName(event.target.value)} onKeyDown={(event) => {
              if (event.key === "Enter") void createProject();
            }} placeholder="Project name" />
            <button onClick={() => void createProject()}>Create</button>
          </div>
        )}
        <div className="project-list">
          {projects.map((item) => (
            <div key={item.id} className={project?.id === item.id ? "project-card selected" : "project-card"}>
              <button className="project-select" onClick={() => selectProject(item)} title={`Open ${item.name}`}>
                <FolderOpen size={16} />
                <span><b>{item.name}</b><small>{item.character_name} · {item.animation_count} animations</small></span>
              </button>
              <div className="item-actions">
                <button title="Rename project" aria-label={`Rename project ${item.name}`} onClick={() => void renameProject(item)}><Pencil size={13} /></button>
                <button title="Delete project and its history" aria-label={`Delete project ${item.name}`} onClick={() => void deleteProject(item)}><Trash2 size={13} /></button>
              </div>
            </div>
          ))}
        </div>

        {historyPanel}
      </aside>
      <main className="center">
        <div className="viewport">
          <div className="view-tools">
            {rigId&&rigId!==character?.id&&<button className="secondary" title="Return to source rig" onClick={()=>setTargetId("")}>Target · Reset</button>}
            <select aria-label="Camera angle" value={view} onChange={e=>setView(e.target.value)}>
              {["Perspective","Front","Side"].map(v=><option key={v}>{v}</option>)}
            </select>
            <div>
              <button title="Draw motion path" aria-pressed={pathMode} onClick={()=>{
                setPathMode(!pathMode); setPlaying(false);
              }}><Waypoints/></button>
              <button title="Floor grid" aria-pressed={grid} onClick={()=>setGrid(!grid)}><Grid3x3/></button>
              <button title="Show skeleton" disabled={!boneNames.length} aria-pressed={bonesVisible} onClick={()=>showBones(!bonesVisible)}><Bone/></button>
              <button title="Reset camera" disabled={!glbUrl} onClick={()=>resetCamera(v=>v+1)}><RotateCcw/></button>
              <button title={focus?"Exit focus mode":"Focus mode"} onClick={()=>setFocus(!focus)}>{focus?<Minimize/>:<Maximize/>}</button>
            </div>
          </div>
          <div className="view-caption">{targetCharacter && <><Box/>{targetCharacter.name} <span>· {boneNames.length} bones</span></>}</div>
          {pathMode && <div className="path-tools">
            <span><Waypoints/>Click the floor to add waypoints</span>
            <label><input type="checkbox" checked={pathClosed} onChange={e=>setPathClosed(e.target.checked)}/> Loop</label>
            <button title="Undo last waypoint" disabled={!path.length} onClick={()=>setPath(path.slice(0,-1))}><Undo2/>Undo</button>
            <button title="Clear motion path" disabled={!path.length} onClick={()=>setPath([])}><Trash2/>Clear</button>
            <button className="primary" onClick={()=>setPathMode(false)}>Done</button>
          </div>}
          <Canvas frameloop={playing||!!facePreview?"always":"demand"} camera={{ position: [3, 2, 4], fov: 45 }}>
            <hemisphereLight args={["#ffffff","#a2b3c9",1.3]} />
            <ambientLight intensity={1.2} />
            <directionalLight position={[4, 8, 6]} intensity={2} castShadow />
            {glbUrl && grid && <CharacterFloorGrid url={glbUrl} onFloor={setFloorY} />}
            {glbUrl&&compare&&<group position={[-.9,0,0]}><CharacterModel
              url={comparison==="before"?glbUrl:API+"/characters/"+comparison+"/model.glb"}
              profile={comparison==="before"?baseline:compareProfile}
              faceConfig={faceConfig} facePreview={facePreview} motion={motion} row={row} index={currentFrame} bonesVisible={bonesVisible}
              onBones={ignoreRig} onParents={ignoreRig} onRigCoverage={ignoreRig}/></group>}
            {glbUrl && <group position={[compare?.9:0,0,0]}><CharacterModel capture={capture}
              url={glbUrl} profile={rigProfile} faceConfig={faceConfig} facePreview={facePreview}
              motion={motion}
              row={row} index={currentFrame} bonesVisible={bonesVisible}
              onBones={setBoneNames} onParents={setParents}
              onRigCoverage={setRigNames}
            /></group>}
            {glbUrl && <CameraFit compare={compare} url={glbUrl} angle={view==="Perspective" && motion?.lounge ? "Lounge" : motion?.fridge && view==="Perspective" ? "Kitchen" : view} reset={reset} />}
            <PathEditor points={path} floorY={floorY} active={pathMode} closed={pathClosed}
              onAdd={point=>setPath(current=>[...current, point])} />
            <OrbitControls makeDefault enabled={!pathMode} enableDamping dampingFactor={.15} />
          </Canvas>
          {!glbUrl && <div className="viewport-empty"><FolderOpen /><b>Import a GLB character</b><span>Preview and animation appear here</span></div>}
        </div>

        <Timeline motion={motion} frame={currentFrame} playing={playing} toggle={toggle} seek={seek} loop={loop} repeat={()=>setLoop(!loop)} keys={keys}
          segments={segments} setSegments={setSegments} span={duration}/>
      </main>
      <aside className="right-panel">
        <div className="tabs">{["Create","Rig Manager","Face","Pose editor"].map(t=>
          <button key={t} aria-pressed={tab===t} onClick={()=>{setTab(t);if(t!=="Create")setPlaying(false)}}>
            {t==="Create"?<WandSparkles/>:t==="Face"?<Activity/>:<Bone/>}{t}</button>)}</div>
        {tab==="Rig Manager"?<RigManager motion={motion} frame={currentFrame} capture={side=>capture.current?.(side)} target={targetPicker} parents={parents} key={rigId} id={rigId} list={boneNames} profile={rigProfile} update={value=>setRigDraft({id:rigId,value})} visible={bonesVisible} show={showBones}/>:tab==="Face"?<FacialRetarget key={rigId} id={rigId} url={glbUrl} bones={modelFaceBones} morphs={modelFaceShapes} config={faceConfig} onChange={updateFaceConfig} onPreview={setFacePreviewState}/>:tab==="Pose editor"?<div className="settings rig-tools">
          <h2>Rig &amp; pose</h2>
          <label><input type="checkbox" checked={bonesVisible} onChange={e => showBones(e.target.checked)} /> Show skeleton</label>
          <label><input type="checkbox" checked={constraints} onChange={e => setConstraints(e.target.checked)} /> Joint limits &amp; floor on save</label>
          <button disabled={!project || isGenerating || !boneNames.length || keys.length>0} onClick={() => generate(true)}>New bind pose</button>
          {character && !boneNames.length && <small>No bones found. Import a skinned character.</small>}
          {motion && row && <PosePanel names={rigNames} limits={limits} frame={currentFrame} row={row}
            keys={keys} busy={isGenerating} seek={seek} save={savePose}
            change={next => {setPlaying(false); setDraft({id:motion.id, keys:next});}} />}
          {motion && <small>{motion.contacts ? "Floor lift ≤ " + (motion.contacts.max_lift_m*100).toFixed(1) + " cm · " + motion.contacts.limited_frames + " frames limited" : "No saved floor correction"}</small>}

          {character && <><div className="stat"><span>Facial rig</span><strong>{canAnimateFace?"Detected":"Unavailable"}</strong></div>
          <details><summary>Bone names ({boneNames.length})</summary><div className="bone-list">{boneNames.map((name,i)=><span key={i}>{name}</span>)}</div></details></>}
        </div>:<>
          <div className="settings">
            <label className="prompt-title" htmlFor="prompt">Motion prompt</label>
            {pinned && engine==="library" && bodyEnabled && <small>Selected clip · {pinned.source_name} <button onClick={()=>pin(null)}>Unlink</button></small>}
            <textarea id="prompt" dir="auto" placeholder="Describe an action or a sequence…" value={prompt} onChange={e=>setPrompt(e.target.value)}/>
            <div className="presets">{QUICK_ACTIONS.map(action=>
              <button key={action.label} onClick={()=>setPrompt(/\bthen\s*$/i.test(prompt)?prompt.trim()+" "+action.prompt:action.prompt)}>{action.label}</button>)}
              <button onClick={()=>setPrompt(/\bthen\s*$/i.test(prompt)?prompt.trim()+" Wave":prompt.trim()?prompt.trim()+" then Wave":"Wave")}>Wave</button>
              <button disabled={!prompt.trim() || /\bthen\s*$/i.test(prompt)} title="Add the next action" onClick={()=>{setPrompt(prompt.trim()+" then "); document.getElementById("prompt")?.focus();}}><Plus/>Then</button>
            </div>
            <div className="divider"/>
            <h2><SlidersHorizontal/> Generation settings</h2>
            <label className="field-label">Motion source
              <select aria-label="Motion source" value={engine} disabled={!bodyEnabled} onChange={e=>setEngine(e.target.value)}>
                <option value="library">Library + procedural fallback</option>
                <option disabled={!trainingStatus?.gen5?.ready} value="gen5">Gen 5 · Compose</option>
                <option disabled={!trainingStatus?.gen4?.ready} value="gen4">Gen 4 · Standalone</option>
                <option disabled={!trainingStatus?.gen3?.ready} value="gen3">Gen 3 · Adaptive</option>
              </select>
            </label>
            {engine==="gen5" && trainingStatus && !trainingStatus.gen5?.ready && <small role="alert">Gen 5 unavailable. {trainingStatus.gen5 ? "Check the local gen5.npz model." : "Restart MotionForge using scripts/start_local.ps1."}</small>}
            {engine==="gen5" && <small>Combine walking, running or jumping with a wave, salute, cheer or clap. Try “walk while waving”.</small>}
            {engine==="gen4" && <small>Generates motion from the local model without source clips.</small>}
            {engine==="gen3" && <small>Matches clips and refines body movement and foot contacts.</small>}
            {useNeural && /then|سپس/i.test(prompt) && <small>Sequences use local clips.</small>}
        <div className="field-grid">
          <label>Duration (sec)
            <input type="number" min="0.1" max="60" step="0.1" value={duration} onChange={(event) => setDuration(Number(event.target.value))} />
          </label>
          <label>Frame rate
            <select value={fps} onChange={(event) => setFps(Number(event.target.value))}>
              <option value={24}>24 FPS</option><option value={30}>30 FPS</option><option value={60}>60 FPS</option>
            </select>
          </label>

            </div>
            <div className="field-grid">
          <label>Emotion
            <select aria-label="Emotion" value={emotion} onChange={(event) => setEmotion(event.target.value)}>
              {["Neutral", "Angry", "Extremely angry", "Happy", "Laughing", "Evil laughter", "Sad", "Crying", "Fear", "Surprise", "Confusion", "Disgust", "Embarrassment", "Suspicion", "Excitement", "Pain", "Sleepiness"].map((item) => <option key={item} value={item}>{item==="Neutral"?"Auto from prompt (Neutral if none)":item}</option>)}
            </select>
          </label>
          <label>Animation style
            <select aria-label="Animation style" value={style} onChange={event=>setStyle(event.target.value)}>
              {["Realistic","Stylized","Cartoon","Highly exaggerated","Slapstick"].map(name=>
                <option key={name} value={name.toLowerCase()}>{name}</option>)}
            </select>
          </label>
          </div>
          {emotion!=="Neutral" && <label className="field-label">Emotion intensity · {emotionIntensity}%
            <input className="range-input" type="range" min="0" max="100" step="1" value={emotionIntensity} onChange={(event) => setEmotionIntensity(Number(event.target.value))} />
          </label>}
          <small>{bodyEnabled ? (canAnimateFace && faceEnabled ? "Body and facial expression" : "Body expression only") : "Facial expression only"} · Applied on generation</small>
          <div className="toggle-list">
            <label><input type="checkbox" checked={bodyEnabled} onChange={(event) => setBodyEnabled(event.target.checked)} /> Body animation</label>
            <label><input type="checkbox" checked={faceEnabled && canAnimateFace} disabled={!canAnimateFace} onChange={(event) => setFaceEnabled(event.target.checked)} /> Facial animation {!canAnimateFace && "· no face rig"}</label>
            <label><input type="checkbox" checked={handsEnabled} onChange={(event) => setHandsEnabled(event.target.checked)} /> Hand and finger motion</label>
            <label><input type="checkbox" checked={rootMotion} onChange={(event) => setRootMotion(event.target.checked)} /> Root motion</label>
            <label><input type="checkbox" checked={seamlessLoop} onChange={(event) => setSeamlessLoop(event.target.checked)} /> Match first & last frames</label>
          </div>
            <label className="field-label">Generation speed · {motionSpeed.toFixed(1)}x
              <input className="range-input" type="range" min="0.5" max="2.5" step="0.1" value={motionSpeed} onChange={(event) => setMotionSpeed(Number(event.target.value))} />
            </label>
            <label className="constraint"><input type="checkbox" checked={constraints} onChange={e=>setConstraints(e.target.checked)}/> Joint limits &amp; floor contact</label>
            {character?.manifest.missing_external_images?.length ? <p>Missing textures: {character.manifest.missing_external_images.join(", ")}</p>:null}
          </div>
          <div className="create-footer">
            {motion && motion.provider!=="bind-pose" && ((motion.emotion!==emotion && !(emotion==="Neutral"&&motion.emotion_inferred_from_prompt)) || motion.style!==style || (emotion!=="Neutral" && Math.round(motion.emotion_intensity*100)!==emotionIntensity)) &&
              <small>Generate again to apply changes. Export uses the current animation.</small>}
            {!project ? <small>Select a project to generate motion.</small> : bodyEnabled && !boneNames.length ? <small>Body animation requires a rigged character.</small> : null}
            {keys.length>0 && <small>Save or reset changes in Pose editor first.</small>}
            <button className="primary generate" onClick={()=>generate()} disabled={isGenerating || (bodyEnabled && ((gen2 && !(engine==="gen5" ? trainingStatus?.gen5?.ready : engine==="gen4" ? trainingStatus?.gen4?.ready : trainingStatus?.gen3?.ready)) || (useNeural && !trainingStatus?.model_ready))) || !project || !character || (!prompt.trim() && !segments.some(item=>item.prompt.trim())) || (bodyEnabled && !boneNames.length) || duration<.1 || duration>60 || !!keys.length || (!bodyEnabled && !(canAnimateFace && faceEnabled))}>
              {isGenerating?<LoaderCircle className="spin"/>:<WandSparkles/>}{isGenerating?"Generating…":"Generate animation"}
            </button>
          </div>
        </>}
      </aside>
      </div>}
      <footer>
        <span className={"status "+statusKind} role="status" title={status}><Activity/>{status}</span>
        {!trainPage && motion && <span title={providerNote}><Layers3/>{providerName} · {mappedJointCount}/{motion.canonical_joints.length} mapped</span>}
      </footer>
      {faceWizard&&faceWizard.id===character?.id&&<div className="face-wizard-backdrop">
        <section className="face-wizard" role="dialog" aria-modal="true" aria-labelledby="face-wizard-title">
          <header><div><ScanFace/><div><h2 id="face-wizard-title">Character setup</h2><span>{character.name}</span></div></div>
            <button className="icon-button" aria-label="Close setup wizard" onClick={()=>setFaceWizard(null)}>×</button></header>
          <div className="wizard-progress">{["Body rig","Face mapping","Animation test"].map((name,i)=><div className={faceWizard.step===i?"active":faceWizard.step>i?"done":""} key={name}><i>{faceWizard.step>i?"✓":i+1}</i>{name}</div>)}</div>
          <div className="wizard-content">
            {faceWizard.step===0?<div className="wizard-stage"><span className="wizard-icon"><Bone/></span>
              <h3>{faceWizard.preparing?"Preparing the character":"Body rig complete"}</h3>
              <p>{faceWizard.preparing?"Finding the skeleton, scanning facial landmarks and fitting skin weights…":faceWizard.scanDetected&&faceWizard.scanDetected>=80?`Scanned ${faceWizard.scanDetected} facial surface points and baked expression targets from the generated facial bones. Review the face mapping and run the preview test next.`:"The face scan could not anchor enough surface points. The rig and fallback facial targets are ready; review their placement and correct any channel manually."}</p>
              <div className="wizard-metrics"><span><b>{boneNames.length}</b> body, finger and face joints</span><span><b>{character.manifest.facial_blend_shapes.length}</b> facial blend shapes</span><span><b>{faceWizard.scanDetected??0}</b> face points mapped</span></div>
            </div>:faceWizard.step===1?<FacialRetarget key={rigId+"-wizard-map"} id={rigId} url={glbUrl} bones={modelFaceBones} morphs={modelFaceShapes} config={faceConfig} onChange={updateFaceConfig} onPreview={setFacePreviewState}/>:<div className="wizard-test">
              <div className="wizard-test-intro"><span className="wizard-icon"><Smile/></span><div><h3>Test facial animation</h3><p>Preview emotion, eye direction and a short spoken line on the character.</p></div></div>
              <FacialRetarget key={rigId+"-wizard-test"} id={rigId} url={glbUrl} bones={modelFaceBones} morphs={modelFaceShapes} config={faceConfig} onChange={updateFaceConfig} onPreview={setFacePreviewState} mode="test"/>
            </div>}
          </div>
          <footer className="wizard-actions">
            <button className="secondary" disabled={faceWizard.step===0||faceWizard.preparing} onClick={()=>setFaceWizard(v=>v?{...v,step:(v.step-1) as 0|1|2}:v)}>Back</button>
            <span>Step {faceWizard.step+1} of 3</span>
            {faceWizard.step<2?<button className="primary" disabled={!!faceWizard.preparing} onClick={()=>setFaceWizard(v=>v?{...v,step:(v.step+1) as 0|1|2}:v)}>{faceWizard.step===0?"Continue to face rig":"Run face test"}</button>:<button className="primary" onClick={()=>{setFaceWizard(null);setTab("Face");setStatus("Facial setup saved for "+character.name);setStatusKind("success");}}>Finish setup</button>}
          </footer>
        </section>
      </div>}
    </div>
  );
}

export default App;

