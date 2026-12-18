import {
  AmbientLight,
  Box3,
  Color,
  DirectionalLight,
  LoadingManager,
  Mesh,
  OrthographicCamera,
  Raycaster,
  Scene,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";

const API="http://127.0.0.1:8010/api";
const FALLBACK_PNG="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0c8AAAAASUVORK5CYII=";

export type FacialScan={points:(number[]|null)[];confidence:number;detected:number;blendshapes:Record<string,number>};
export type FaceImageAsset={name:string;blob:Blob};

function renderBlob(canvas:HTMLCanvasElement):Promise<Blob>{
  return new Promise((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(Error("Could not capture the face scan")),"image/png"));
}

/** Render the source mesh from the front, detect 3D face landmarks, then project
 * each image landmark back onto the character surface with a camera ray. */
export async function scanFacialLandmarks(data:ArrayBuffer,assets:FaceImageAsset[]=[]):Promise<FacialScan>{
  const {GLTFLoader}=await import("three/addons/loaders/GLTFLoader.js");
  const manager=new LoadingManager();
  const imageUrls=assets.map(asset=>({name:asset.name.replace(/\\/g,"/").split("/").filter(Boolean).join("/").toLowerCase(),url:URL.createObjectURL(asset.blob)}));
  const clean=(value:string)=>{try{return decodeURIComponent(new URL(value,location.href).pathname).replace(/\\/g,"/").split("/").filter(Boolean).join("/").toLowerCase()}catch{return value.replace(/\\/g,"/").toLowerCase()}};
  manager.setURLModifier(url=>{
    if(url.startsWith("data:")||url.startsWith("blob:"))return url;
    const path=clean(url),match=imageUrls.find(asset=>path===asset.name||path.endsWith("/"+asset.name)||asset.name.endsWith("/"+path));
    return match?.url??FALLBACK_PNG;
  });
  const loader=new GLTFLoader(manager);
  let gltf:any;
  try{gltf=await new Promise<any>((resolve,reject)=>loader.parse(data.slice(0),"",resolve,reject));}
  catch(error){imageUrls.forEach(asset=>URL.revokeObjectURL(asset.url));throw error;}
  const root=gltf.scene;
  root.updateMatrixWorld(true);
  const box=new Box3().setFromObject(root);
  if(box.isEmpty())throw Error("The character mesh is empty");
  const size=box.getSize(new Vector3()),height=size.y;
  if(!(height>0))throw Error("The character must be upright on the Y axis for face scanning");
  const target=new Vector3(box.min.x+size.x*.5,box.min.y+height*.905,box.max.z);
  const viewHeight=height*.36;
  const camera=new OrthographicCamera(-viewHeight/2,viewHeight/2,viewHeight/2,-viewHeight/2,height*.001,height*12);
  camera.up.set(0,1,0);camera.updateProjectionMatrix();

  const scene=new Scene();scene.background=new Color(0xe4e5e8);
  scene.add(root);
  scene.add(new AmbientLight(0xffffff,2.1));
  const key=new DirectionalLight(0xffffff,2.3);key.position.set(-1.3,1.8,2.5);scene.add(key);
  const fill=new DirectionalLight(0xffdfd0,.8);fill.position.set(1,-.3,1.4);scene.add(fill);
  const meshes:Mesh[]=[];
  root.traverse((object:any)=>{
    if(object.isMesh){object.frustumCulled=false;meshes.push(object as Mesh);}
  });
  if(!meshes.length){imageUrls.forEach(asset=>URL.revokeObjectURL(asset.url));throw Error("The character has no renderable mesh");}
  let renderer:WebGLRenderer|undefined;
  try{
    renderer=new WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true,powerPreference:"low-power"});
    renderer.setSize(768,768,false);renderer.setPixelRatio(1);
    renderer.setClearColor(0xe4e5e8,1);
    let best:FacialScan={points:[],confidence:0,detected:0,blendshapes:{}};
    // Imported characters use different forward axes. Probe the four horizontal
    // views and keep the one that anchors the most landmarks onto the mesh.
    for(const direction of [new Vector3(0,0,1),new Vector3(0,0,-1),new Vector3(1,0,0),new Vector3(-1,0,0)]){
      camera.position.copy(target).addScaledVector(direction,height*2.8);
      camera.lookAt(target);camera.updateMatrixWorld(true);
      renderer.render(scene,camera);
      const form=new FormData();form.append("file",await renderBlob(renderer.domElement),"face-scan.png");
      const response=await fetch(`${API}/rig/face-landmarks`,{method:"POST",body:form});
      if(!response.ok)throw Error(`Face landmark scan failed (${response.status}): ${(await response.text()).slice(0,240)}`);
      const result=await response.json() as {landmarks:number[][];confidence:number;blendshapes:Record<string,number>};
      if(!result.landmarks?.length)continue;
      const raycaster=new Raycaster(),ndc=new Vector2(),points:(number[]|null)[]=[];
      for(const landmark of result.landmarks){
        const [x,y]=landmark;
        if(!Number.isFinite(x)||!Number.isFinite(y)||x<0||x>1||y<0||y>1){points.push(null);continue;}
        ndc.set(2*x-1,1-2*y);raycaster.setFromCamera(ndc,camera);
        const hit=raycaster.intersectObjects(meshes,false)[0];
        points.push(hit?.point.toArray()??null);
      }
      const detected=points.reduce((count,point)=>count+(point?1:0),0);
      if(detected>best.detected)best={points,confidence:result.confidence*(detected/Math.max(1,points.length)),detected,blendshapes:result.blendshapes??{}};
    }
    return best;
  }finally{
    renderer?.dispose();renderer?.forceContextLoss();
    for(const mesh of meshes){mesh.geometry.dispose();const materials=Array.isArray(mesh.material)?mesh.material:[mesh.material];materials.forEach(material=>material.dispose());}
    imageUrls.forEach(asset=>URL.revokeObjectURL(asset.url));
  }
}
