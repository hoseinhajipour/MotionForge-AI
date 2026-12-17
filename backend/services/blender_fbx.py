"""Blender background entry point for the studio's baked animation."""
import sys

import bpy


def main():
    source, output, fps, frames = sys.argv[sys.argv.index("--") + 1:]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(fps)
    scene.render.fps_base = 1.0
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=source):
        raise RuntimeError("Could not import GLB")
    if not bpy.data.actions or not any(o.type == "MESH" for o in scene.objects):
        raise RuntimeError("Missing animated mesh")
    # Three.js exports keys at 0 through frame_count, including the final hold.
    scene.frame_start = 0
    scene.frame_end = int(frames)
    scene.frame_set(0)
    result = bpy.ops.export_scene.fbx(
        filepath=output, object_types={"ARMATURE", "MESH", "EMPTY"},
        use_selection=False, add_leaf_bones=False, use_mesh_modifiers=False,
        bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
        bake_anim_step=1.0, bake_anim_simplify_factor=0.0,
        axis_forward="-Z", axis_up="Y", path_mode="COPY", embed_textures=True,
    )
    if "FINISHED" not in result:
        raise RuntimeError("FBX bake failed")


if __name__ == "__main__":
    main()
