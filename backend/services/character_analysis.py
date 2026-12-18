import json
import re
import struct
from pathlib import Path

FACIAL_BONE_PATTERN = re.compile(r"(face|facial|jaw|mandible|mouth|lip|brow|cheek|tongue|eye|eyelid)", re.IGNORECASE)
FACIAL_MORPH_PATTERN = re.compile(
    r"(face|jaw|eye|eyelid|mouth|lip|brow|cheek|tongue|nose|smile|frown|blink|sneer)",
    re.IGNORECASE,
)


def _read_glb_json(path: Path):
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        return None
    json_length = struct.unpack_from("<I", data, 12)[0]
    json_type = struct.unpack_from("<I", data, 16)[0]
    if json_type != 0x4E4F534A:
        return None
    return json.loads(data[20:20 + json_length].decode("utf-8"))


def _target_names(extras: dict) -> list[str]:
    names = []
    for key in ("targetNames", "blendShapeNames", "shapeKeys", "morphTargetNames"):
        value = extras.get(key)
        if isinstance(value, list):
            names.extend(name for name in value if isinstance(name, str) and name.strip())
    return names


def has_facial_animation_data(manifest: dict) -> bool:
    if manifest.get("facial_blend_shapes"):
        return True
    return any(FACIAL_BONE_PATTERN.search(name) for name in manifest.get("facial_bones", []))


def analyze_character(path: Path) -> dict:
    extension = path.suffix.lower()
    gltf = _read_glb_json(path) if extension == ".glb" else None
    nodes = gltf.get("nodes", []) if gltf else []
    skins = gltf.get("skins", []) if gltf else []
    meshes = gltf.get("meshes", []) if gltf else []
    animations = gltf.get("animations", []) if gltf else []

    node_names = [node.get("name", f"node_{i}") for i, node in enumerate(nodes)]
    bone_names = []
    for skin in skins:
        bone_names.extend(node_names[i] for i in skin.get("joints", []) if i < len(node_names))
    unique_bones = list(dict.fromkeys(bone_names))

    morph_names = []
    for mesh in meshes:
        extras = mesh.get("extras")
        if isinstance(extras, dict):
            morph_names.extend(_target_names(extras))
    for node in nodes:
        extras = node.get("extras")
        if isinstance(extras, dict):
            morph_names.extend(_target_names(extras))
    unique_morphs = list(dict.fromkeys(morph_names))
    facial_morphs = [name for name in unique_morphs if FACIAL_MORPH_PATTERN.search(name)]
    facial_bones = [name for name in unique_bones if FACIAL_BONE_PATTERN.search(name)]
    facial_controls = has_facial_animation_data({
        "facial_blend_shapes": facial_morphs,
        "facial_bones": facial_bones,
    })

    if unique_bones:
        character_type = "fully_rigged" if unique_morphs else "body_rigged"
    else:
        character_type = "unrigged"

    mesh_count = len(meshes)
    vertex_count = 0
    triangle_count = 0
    if gltf:
        accessors = gltf.get("accessors", [])
        for mesh in meshes:
            for primitive in mesh.get("primitives", []):
                position = primitive.get("attributes", {}).get("POSITION")
                if position is not None and position < len(accessors):
                    vertex_count += accessors[position].get("count", 0)
                indices = primitive.get("indices")
                if indices is not None and indices < len(accessors):
                    triangle_count += accessors[indices].get("count", 0) // 3

    return {
        "character_type": "fully_rigged" if unique_bones and facial_controls else character_type,
        "mesh_count": mesh_count,
        "vertex_count": vertex_count,
        "triangle_count": triangle_count,
        "materials": gltf.get("materials", []) if gltf else [],
        "texture_count": len(gltf.get("textures", [])) if gltf else 0,
        "image_count": len(gltf.get("images", [])) if gltf else 0,
        "skeleton": {
            "root": unique_bones[0] if unique_bones else None,
            "bone_count": len(unique_bones),
            "bone_names": unique_bones,
        },
        "morph_targets": unique_morphs,
        "facial_blend_shapes": facial_morphs,
        "facial_bones": facial_bones,
        "external_images": [
            image["uri"]
            for image in (gltf.get("images", []) if gltf else [])
            if isinstance(image.get("uri"), str) and not image["uri"].startswith("data:")
        ],
        "existing_animations": [item.get("name", f"animation_{i}") for i, item in enumerate(animations)],
        "orientation": "unknown",
        "scale": "unknown",
        "bounding_box": None,
        "capabilities": {
            "body_animation": bool(unique_bones),
            "facial_animation": facial_controls,
            "facial_blend_shapes": bool(unique_morphs),
            "facial_bones": bool(facial_bones),
            "hand_animation": bool(unique_bones),
            "audio_lipsync": False,
            "auto_rigging": False,
        },
        "source_format": extension.lstrip("."),
    }
