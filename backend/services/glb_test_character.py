import json
import struct
from pathlib import Path


def write_test_glb(
    path: Path,
    with_morph_names: bool = True,
    face_bone_name: str = "head",
    target_names: list[str] | None = None,
) -> None:
    gltf = {
        "asset": {"version": "2.0", "generator": "MotionForge test"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "root", "children": [1]}, {"name": face_bone_name}],
        "meshes": [{
            "name": "test_mesh",
            "extras": {
                "targetNames": target_names or ["jawOpen", "mouthSmileLeft"]
            } if with_morph_names else None,
        }],
        "skins": [{"joints": [0, 1]}],
        "accessors": [
            {"componentType": 5126, "count": 3, "type": "VEC3"},
            {"componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "materials": [{
            "extensions": {
                "KHR_materials_pbrSpecularGlossiness": {
                    "diffuseFactor": [1.0, 0.8, 0.6, 1.0],
                    "diffuseTexture": {"index": 0},
                    "glossinessFactor": 0.25,
                },
            },
        }],
        "extensionsUsed": ["KHR_materials_pbrSpecularGlossiness"],
        "extensionsRequired": ["KHR_materials_pbrSpecularGlossiness"],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 2, "mimeType": "image/png"}],
    }
    gltf["meshes"][0]["primitives"] = [{
        "attributes": {"POSITION": 0},
        "indices": 1,
        "targets": [{"POSITION": 2}],
    }]
    content = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    content += b" " * ((4 - len(content) % 4) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(content))
    chunk_header = struct.pack("<II", len(content), 0x4E4F534A)
    path.write_bytes(header + chunk_header + content)
