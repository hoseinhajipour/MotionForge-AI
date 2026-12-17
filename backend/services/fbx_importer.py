import json
import subprocess
from pathlib import Path

from rigging.canonical_skeleton import CANONICAL_JOINTS


JOINT_ALIASES = {
    "root": ["root"],
    "hips": ["hips", "pelvis"],
    "spine": ["spine"],
    "chest": ["spine1", "chest"],
    "upper_chest": ["spine2", "spine3", "upperchest"],
    "neck": ["neck"],
    "head": ["head"],
    "left_clavicle": ["leftshoulder"],
    "left_shoulder": ["leftshoulder"],
    "left_upper_arm": ["leftarm", "leftupperarm"],
    "left_forearm": ["leftforearm", "leftlowerarm"],
    "left_hand": ["lefthand"],
    "right_clavicle": ["rightshoulder"],
    "right_shoulder": ["rightshoulder"],
    "right_upper_arm": ["rightarm", "rightupperarm"],
    "right_forearm": ["rightforearm", "rightlowerarm"],
    "right_hand": ["righthand"],
    "left_upper_leg": ["leftupleg", "leftthigh"],
    "left_lower_leg": ["leftleg", "leftshin"],
    "left_foot": ["leftfoot"],
    "left_toe": ["lefttoebase", "lefttoe"],
    "right_upper_leg": ["rightupleg", "rightthigh"],
    "right_lower_leg": ["rightleg", "rightshin"],
    "right_foot": ["rightfoot"],
    "right_toe": ["righttoebase", "righttoe"],
}

for _side in ("left", "right"):
    for _finger in ("thumb", "index", "middle", "ring", "pinky"):
        for _part in (1, 2, 3):
            JOINT_ALIASES[f"{_side}_{_finger}_{_part}"] = [
                f"{_side}{_finger}{_part}",
                f"{_side}hand{_finger}{_part}",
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
canonical_joints = __CANONICAL_JOINTS__
joint_aliases = __JOINT_ALIASES__

def normalize(name):
    value = re.sub(r"[^a-z0-9]", "", name.lower())
    if value.startswith("mixamorig"):
        value = value[len("mixamorig"):]
    return value

bpy.ops.import_scene.fbx(filepath=str(input_path))
armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
if not armatures:
    raise RuntimeError("No armature was found in the FBX file.")
armature = armatures[0]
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
if len(mapped) < 8:
    raise RuntimeError("Could not map enough Mixamo bones to the MotionForge humanoid skeleton.")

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
        position = hips.matrix_basis.to_translation() if hips else None
        if position:
            root_positions.append([
                float(position.x * armature.scale.x),
                float(position.y * armature.scale.y),
                float(position.z * armature.scale.z),
            ])
        else:
            root_positions.append([0.0, 0.0, 0.0])
    origin = root_positions[0]
    root_positions = [[axis - origin[index] for index, axis in enumerate(position)] for position in root_positions]
    clips.append({
        "action": action.name,
        "fps": float(scene.render.fps) / max(float(scene.render.fps_base), 0.0001),
        "body_rotations": rotations,
        "root_translation": root_positions,
    })

if not clips:
    raise RuntimeError("The FBX contains no usable animation frames.")
output_path.write_text(json.dumps({"clips": clips}), encoding="utf-8")
'''


def run_fbx_import(blender_executable: str, fbx_path: Path, output_path: Path) -> list[dict]:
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
