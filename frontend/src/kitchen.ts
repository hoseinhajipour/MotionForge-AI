import * as T from "three";

export type Fridge = {scale:number; frames:number[][]};

export type Lounge = {center:number[];scale:number};
export function lounge({center,scale}:Lounge) {
  const scene=new T.Group();
  scene.position.fromArray(center);
  scene.scale.setScalar(scale);
  const floor=-center[1]/scale;
  function block(x:number,y:number,z:number,w:number,h:number,d:number,color:number) {
    const mesh=new T.Mesh(new T.BoxGeometry(w,h,d),new T.MeshStandardMaterial({color}));
    mesh.position.set(x,y,z);
    scene.add(mesh);
  }
  block(0,-.17,0,1.94,.26,.68,0x334956);
  block(0,.27,-.32,1.94,.7,.15,0x4c6975);
  for(const sign of [-1,1]) {
    block(sign*.47,-.052,.02,.93,.104,.62,0x597c86);
    block(sign*.93,.04,0,.15,.4,.7,0x405e6c);
    for(const z of [-.24,.24]) block(sign*.82,(floor-.30)/2,z,.085,Math.max(.01,-floor-.30),.085,0x503b30);
  }
  block(0,floor+.98,1.65,1.32,.76,.065,0x172431);
  block(0,floor+.98,1.61,1.26,.70,.018,0x507fa6);
  block(0,floor+.28,1.7,1.5,.56,.37,0x584738);
  block(0,floor+.59,1.68,.46,.08,.19,0x172431);
  return scene;
}

export function kitchen(scale:number) {
  const scene = new T.Group(), door = new T.Group(), bottle = new T.Group();
  scene.add(door,bottle);
  function box(parent:T.Group,x:number,y:number,z:number,w:number,h:number,d:number,color:number) {
    const mesh = new T.Mesh(new T.BoxGeometry(w,h,d),new T.MeshStandardMaterial({color}));
    mesh.position.set(x,y,z);
    parent.add(mesh);
  }
  const enamel=0x9fb7be, liner=0xe0edef;
  box(scene,.24,.89,.83,.62,1.78,.045,enamel);
  for(const x of [-.055,.535]) box(scene,x,.89,.63,.03,1.78,.4,liner);
  for(const y of [.03,.68,1.10,1.51,1.76]) box(scene,.24,y,.63,.57,.024,.4,liner);
  box(scene,.24,.36,.45,.56,.67,.04,enamel);
  door.position.set(.54,0,.43);
  box(door,-.30,1.24,0,.60,1.06,.035,enamel);
  box(door,-.43,1.26,-.04,.025,.32,.035,0x354956);
  for (const [radius,height,y,color] of [[.036,.19,-.025,0x008e87],[.037,.064,-.02,0xffcb66],[.018,.07,.105,0x006860]]) {
    const mesh = new T.Mesh(new T.CylinderGeometry(radius,radius,height,24),new T.MeshStandardMaterial({color}));
    mesh.position.y=y;
    bottle.add(mesh);
  }
  scene.scale.setScalar(scale);
  function pose([angle,x,y,z,tilt]:number[]) {
    door.rotation.y=-angle;
    bottle.position.set(x,y,z).divideScalar(scale);
    bottle.rotation.x=-tilt;
  }
  return {scene,door,bottle,pose};
}
