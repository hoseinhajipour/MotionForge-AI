import json
import subprocess
from pathlib import Path

from rigging.canonical_skeleton import CANONICAL_JOINTS


JOINT_ALIASES = {
    # Mixamo, Unity Humanoid, Unreal Mannequin/Manny, and common biped names.
    "root": ["root", "rootbone", "motionroot", "rootmotion"],
    "hips": ["hips", "hip", "pelvis", "bip001pelvis", "j_bip_c_hips", "chips"],
    "spine": ["spine", "spine0", "spine01", "bip001spine"],
    "chest": ["spine1", "spine02", "chest", "bip001spine1"],
    "upper_chest": ["spine2", "spine03", "spine3", "upperchest", "chest2"],
    "neck": ["neck", "neck01", "neck1"],
    "head": ["head", "head01", "head1"],
    "left_clavicle": ["leftshoulder", "leftclavicle", "claviclel", "lclavicle", "shoulderl"],
    "left_shoulder": ["leftshoulder", "leftclavicle", "claviclel", "lclavicle", "shoulderl"],
    "left_upper_arm": ["leftarm", "leftupperarm", "upperarml", "lupperarm", "arm_l"],
    "left_forearm": ["leftforearm", "leftlowerarm", "lowerarml", "forearml", "llowerarm", "lforearm"],
    "left_hand": ["lefthand", "handl", "lhand"],
    "right_clavicle": ["rightshoulder", "rightclavicle", "clavicler", "rclavicle", "shoulderr"],
    "right_shoulder": ["rightshoulder", "rightclavicle", "clavicler", "rclavicle", "shoulderr"],
    "right_upper_arm": ["rightarm", "rightupperarm", "upperarmr", "rupperarm", "arm_r"],
    "right_forearm": ["rightforearm", "rightlowerarm", "lowerarmr", "forearmr", "rlowerarm", "rforearm"],
    "right_hand": ["righthand", "handr", "rhand"],
    "left_upper_leg": ["leftupleg", "leftthigh", "thighl", "lthigh", "upperlegl"],
    "left_lower_leg": ["leftleg", "leftshin", "calfl", "shinl", "lowerlegl", "lcalf", "lshin"],
    "left_foot": ["leftfoot", "footl", "lfoot"],
    "left_toe": ["lefttoebase", "lefttoe", "balll", "toel", "ltoe"],
    "right_upper_leg": ["rightupleg", "rightthigh", "thighr", "rthigh", "upperlegr"],
    "right_lower_leg": ["rightleg", "rightshin", "calfr", "shinr", "lowerlegr", "rcalf", "rshin"],
    "right_foot": ["rightfoot", "footr", "rfoot"],
    "right_toe": ["righttoebase", "righttoe", "ballr", "toer", "rtoe"],
}

for _side in ("left", "right"):
    for _finger in ("thumb", "index", "middle", "ring", "pinky"):
        for _part in (1, 2, 3):
            JOINT_ALIASES[f"{_side}_{_finger}_{_part}"] = [
                f"{_side}{_finger}{_part}",
                f"{_side}hand{_finger}{_part}",
                f"{_finger}{_part}{'l' if _side == 'left' else 'r'}",
                f"{_finger}0{_part}{'l' if _side == 'left' else 'r'}",
                f"{'l' if _side == 'left' else 'r'}{_finger}{_part}",
            ]


_BLENDER_SCRIPT = r'''
import bpy
import json
import math
import re
import sys
from pathlib import Path

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
values = dict(zip(argv[::2], argv[1::2]))
input_path = Path(values["--input"])
output_path = Path(values["--output"])
requested_profile = values.get("--profile", "auto").lower()
canonical_joints = __CANONICAL_JOINTS__
joint_aliases = __JOINT_ALIASES__

def normalize(name):
    value = re.sub(r"[^a-z0-9]", "", name.lower())
    for prefix in ("mixamorig", "bip001", "bip01", "armature", "jbip"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    return value

bpy.ops.import_scene.fbx(filepath=str(input_path))
armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
if not armatures:
    raise RuntimeError("No armature was found in the FBX file.")
armature = armatures[0]
raw_bone_names = [bone.name for bone in armature.pose.bones]
normalized_names = {normalize(name) for name in raw_bone_names}
if any(name.lower().startswith("mixamorig") for name in raw_bone_names):
    detected_profile = "mixamo"
elif any(name.endswith(("_l", "_r")) for name in raw_bone_names) and any(
        name in normalized_names for name in ("upperarml", "lowerarml", "thighl", "calfl")):
    detected_profile = "unreal"
elif any(name in normalized_names for name in ("upperchest", "leftupperarm", "leftlowerarm", "lefttoes")):
    detected_profile = "unity"
else:
    detected_profile = "generic"
if requested_profile in ("mixamo", "unity", "unreal") and detected_profile == "generic":
    detected_profile = requested_profile
bone_names = {normalize(bone.name): bone for bone in armature.pose.bones}
mapped = {}
mapped_bones = set()
for joint in canonical_joints:
    candidates = joint_aliases.get(joint, [normalize(joint)])
    for candidate in candidates:
        bone = bone_names.get(normalize(candidate))
        if bone is not None and bone.name not in mapped_bones:
            mapped[joint] = bone
            mapped_bones.add(bone.name)
            break
core_joints = {
    "hips", "spine", "head", "left_upper_arm", "left_forearm", "left_hand",
    "right_upper_arm", "right_forearm", "right_hand", "left_upper_leg",
    "left_lower_leg", "left_foot", "right_upper_leg", "right_lower_leg", "right_foot",
}
core_coverage = len(core_joints.intersection(mapped))
if len(mapped) < 12 or core_coverage < 11:
    raise RuntimeError(
        f"Only {len(mapped)} humanoid bones mapped ({core_coverage}/15 core bones). "
        "Expected a Mixamo, Unity Humanoid, Unreal Mannequin, or mapped biped rig."
    )

actions = [action for action in bpy.data.actions if action.users > 0]
if armature.animation_data and armature.animation_data.action:
    active_action = armature.animation_data.action
    if active_action not in actions:
        actions.insert(0, active_action)
if not actions:
    raise RuntimeError("No animation action was found in the FBX file.")

clips = []
scene = bpy.context.scene
hips = mapped.get("hips")
root_bone = mapped.get("root")
for action in actions:
    if armature.animation_data is None:
        armature.animation_data_create()
    armature.animation_data.action = action
    start = int(math.floor(action.frame_range[0]))
    end = int(math.ceil(action.frame_range[1]))
    frame_numbers = list(range(start, end + 1))
    if not frame_numbers or len(frame_numbers) > 6000:
        continue
    rotations = []
    root_positions = []
    hip_positions = []
    for frame_number in frame_numbers:
        scene.frame_set(frame_number)
        bpy.context.view_layer.update()
        frame_pose = []
        for joint in canonical_joints:
            bone = mapped.get(joint)
            if bone is None:
                frame_pose.append([0.0, 0.0, 0.0])
                continue
            euler = bone.matrix_basis.to_euler("XYZ")
            frame_pose.append([float(euler.x), float(euler.y), float(euler.z)])
        rotations.append(frame_pose)
        for bone, positions in ((root_bone, root_positions), (hips, hip_positions)):
            position = bone.matrix_basis.to_translation() if bone else None
            positions.append([
                float(position.x * armature.scale.x),
                float(position.y * armature.scale.y),
                float(position.z * armature.scale.z),
            ] if position else [0.0, 0.0, 0.0])
    def movement_span(values):
        origin = values[0]
        return max(math.sqrt(sum((point[axis] - origin[axis]) ** 2 for axis in range(3))) for point in values)
    # UE root-motion exports animate the root bone; Mixamo/Unity clips often
    # carry the translation on Hips instead. Prefer the moving track.
    if root_bone and movement_span(root_positions) > max(0.005, movement_span(hip_positions) * 0.5):
        root_positions = root_positions
    else:
        root_positions = hip_positions
    origin = root_positions[0]
    root_positions = [[axis - origin[index] for index, axis in enumerate(position)] for position in root_positions]
    clips.append({
        "action": action.name,
        "fps": float(scene.render.fps) / max(float(scene.render.fps_base), 0.0001),
        "body_rotations": rotations,
        "root_translation": root_positions,
        "source_profile": detected_profile,
        "mapped_joints": len(mapped),
        "core_coverage": core_coverage,
        "mapping_confidence": round(core_coverage / len(core_joints), 4),
    })

if not clips:
    raise RuntimeError("The FBX contains no usable animation frames.")
output_path.write_text(json.dumps({"clips": clips}), encoding="utf-8")
'''


def run_fbx_import(
    blender_executable: str,
    fbx_path: Path,
    output_path: Path,
    rig_profile: str = "auto",
) -> list[dict]:
    script_path = output_path.parent / "extract_fbx_motion.py"
    script = (
        _BLENDER_SCRIPT
        .replace("__CANONICAL_JOINTS__", repr(CANONICAL_JOINTS))
        .replace("__JOINT_ALIASES__", repr(JOINT_ALIASES))
    )
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [
            blender_executable,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script_path),
            "--",
            "--input",
            str(fbx_path),
            "--output",
            str(output_path),
            "--profile",
            rig_profile,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0 or not output_path.is_file():
        detail = result.stderr[-3000:] or result.stdout[-3000:] or "Blender did not produce motion data."
        raise RuntimeError(detail)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    clips = payload.get("clips")
    if not isinstance(clips, list) or not clips:
        raise RuntimeError("No animation clips were extracted from the FBX file.")
    return clips
