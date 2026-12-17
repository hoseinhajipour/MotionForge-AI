import json
import struct
from pathlib import Path

from backend.services.character_analysis import _read_glb_json


SPEC_GLOSS_EXTENSION = "KHR_materials_pbrSpecularGlossiness"


def prepare_glb_preview(source: Path) -> Path:
    gltf = _read_glb_json(source)
    if not gltf:
        return source

    changed = False
    for material in gltf.get("materials", []):
        extensions = material.get("extensions") or {}
        spec_gloss = extensions.pop(SPEC_GLOSS_EXTENSION, None)
        if not spec_gloss:
            continue
        pbr = material.setdefault("pbrMetallicRoughness", {})
        if "diffuseFactor" in spec_gloss:
            pbr["baseColorFactor"] = spec_gloss["diffuseFactor"]
        if "diffuseTexture" in spec_gloss:
            pbr["baseColorTexture"] = spec_gloss["diffuseTexture"]
        if "glossinessFactor" in spec_gloss:
            pbr["roughnessFactor"] = 1.0 - spec_gloss["glossinessFactor"]
        material["extensions"] = extensions
        changed = True

    if not changed:
        return source

    for key in ("extensionsUsed", "extensionsRequired"):
        if key in gltf:
            gltf[key] = [name for name in gltf[key] if name != SPEC_GLOSS_EXTENSION]

    original = source.read_bytes()
    json_chunk_length = struct.unpack_from("<I", original, 12)[0]
    json_chunk_end = 20 + json_chunk_length
    json_chunk = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    trailing_chunks = original[json_chunk_end:]
    total_length = 12 + 8 + len(json_chunk) + len(trailing_chunks)
    preview = source.with_name(f"{source.stem}.preview{source.suffix}")
    preview.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total_length)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + trailing_chunks
    )
    return preview
