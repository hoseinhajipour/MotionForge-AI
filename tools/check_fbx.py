"""Reopen the browser downloads and check that actual joint motion survived."""
from pathlib import Path
import sys
import bpy


folder = Path(sys.argv[-1])
for extension in ("glb", "fbx"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    source = str(folder / ("test." + extension))
    if extension == "glb":
        bpy.ops.import_scene.gltf(filepath=source)
    else:
        bpy.ops.import_scene.fbx(filepath=source, anim_offset=0)
    armature = next(obj for obj in scene.objects if obj.type == "ARMATURE")
    assert any(obj.type == "MESH" for obj in scene.objects)
    action = armature.animation_data.action
    start, end = action.frame_range
    seconds = (end - start) * scene.render.fps_base / scene.render.fps
    print(extension, len(armature.pose.bones), "bones", start, end, seconds, "seconds")
    assert abs(seconds - 4.0) < .05
    poses = []
    for i in range(10):
        scene.frame_set(round(start + (end-start)*i/10))
        poses.append([b.matrix.to_quaternion() for b in armature.pose.bones])
    moving = sum(any(abs(p[j].dot(q)) < .999 for p in poses[1:]) for j,q in enumerate(poses[0]))
    print(extension, moving, "moving bones")
    assert moving > 10
