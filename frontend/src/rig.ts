import * as THREE from "three";
const JOINT_ALIASES: Record<string, string[]> = {
  root: ["rootjoint"],
  hips: ["pelvis"],
  chest: ["spine1", "chest"],
  upper_chest: ["spine2", "spine3", "upperchest"],
  left_clavicle: ["leftclavicle", "leftshoulder"],
  right_clavicle: ["rightclavicle", "rightshoulder"],
  left_shoulder: ["leftshoulder"],
  right_shoulder: ["rightshoulder"],
  left_upper_arm: ["leftarm"],
  right_upper_arm: ["rightarm"],
  left_upper_leg: ["leftupleg", "leftthigh"],
  right_upper_leg: ["rightupleg", "rightthigh"],
  left_lower_leg: ["leftleg", "leftshin"],
  right_lower_leg: ["rightleg", "rightshin"],
  left_toe: ["lefttoebase"],
  right_toe: ["righttoebase"],
};

for (const side of ["left", "right"]) {
  for (const finger of ["thumb", "index", "middle", "ring", "pinky"]) {
    for (const part of [1, 2, 3]) {
      JOINT_ALIASES[`${side}_${finger}_${part}`] = [
        `${side}${finger}${part}`,
        `${side}hand${finger}${part}`,
      ];
    }
  }
}

export function normalizeRigName(name: string): string {
  return name
    .toLowerCase()
    .replace(/^mixamorig\d*/, "")
    .replace(/[.]\d{3}$/, "")
    .replace(/[^a-z0-9]/g, "")
}


export function mapBones(scene:THREE.Object3D, joints:string[]) {
  const lookup = new Map<string, THREE.Bone>();
  scene.traverse(obj => {
    if (obj instanceof THREE.Bone) lookup.set(normalizeRigName(obj.name), obj);
  });
  const used = new Set<THREE.Bone>();
  return joints.map(name => {
    const bone = [name, ...(JOINT_ALIASES[name] ?? [])]
      .map(n => lookup.get(normalizeRigName(n))).find(b => b && !used.has(b));
    if (bone) used.add(bone);
    return bone;
  });
}
