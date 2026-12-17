import json
import os
import re
import shutil
import subprocess
import struct
import tempfile
from pathlib import Path

from backend.core.config import BLENDER_EXECUTABLE


def find_blender() -> str | None:
    def version_key(executable: Path) -> tuple[int, ...]:
        match = re.search(r"\d+(?:\.\d+)*", executable.parent.name)
        return tuple(int(part) for part in match.group().split(".")) if match else ()

    candidates = [Path(BLENDER_EXECUTABLE)] if BLENDER_EXECUTABLE else []
    install_roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Blender Foundation",
    ]
    versioned_candidates = [
        executable
        for root in install_roots
        for executable in root.glob("Blender */blender.exe")
    ]
    versioned_candidates.sort(key=version_key, reverse=True)
    candidates.extend(versioned_candidates)
    candidates.extend(
        [
            root / "Blender" / "blender.exe"
            for root in install_roots
        ]
    )
    candidates.extend([
        r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender\blender.exe",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return shutil.which("blender.exe") or shutil.which("blender")


def blender_export_status() -> dict:
    executable = find_blender()
    return {
        "available": executable is not None,
        "executable": executable,
        "formats": ["blend", "glb", "fbx"] if executable else [],
    }


def convert_animated_glb(executable, upload, fps, frames):
    """Convert a self-contained studio GLB without touching the saved project."""
    header = upload.read(20)
    if len(header) != 20:
        raise ValueError("Incomplete GLB file.")
    magic, version, size, length, kind = struct.unpack("<4sIIII", header)
    if magic != b"glTF" or version != 2 or kind != 0x4E4F534A or length > 32*1024**2:
        raise ValueError("Expected a GLB 2.0 animation.")
    if size > 512*1024**2 or size != upload.seek(0, 2):
        raise ValueError("Invalid GLB size or file larger than 512 MiB.")
    upload.seek(20)
    doc = json.loads(upload.read(length))
    if not isinstance(doc, dict) or not doc.get("animations") or not doc.get("meshes"):
        raise ValueError("The GLB needs an animated character.")
    for key in ("buffers", "images"):
        if any(not isinstance(entry, dict) or "uri" in entry for entry in doc.get(key, [])):
            raise ValueError("All GLB resources must be embedded.")
    with tempfile.TemporaryDirectory(prefix="motionforge-fbx-") as directory:
        source = Path(directory) / "animation.glb"
        target = source.with_suffix(".fbx")
        upload.seek(0)
        with source.open("wb") as stream:
            shutil.copyfileobj(upload, stream)
        script = Path(__file__).with_name("blender_fbx.py")
        result = subprocess.run(
            [executable, "--background", "--factory-startup", "--disable-autoexec",
             "--python-exit-code", "1", "--python", str(script.resolve()), "--",
             str(source), str(target), str(fps), str(frames)],
            cwd=directory, capture_output=True, timeout=240,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode or not target.is_file():
            raise RuntimeError((result.stdout + result.stderr)[-1800:].decode("utf-8", "replace"))
        binary = target.read_bytes()
        if not binary.startswith(b"Kaydara FBX Binary"):
            raise RuntimeError("Invalid Blender output")
        return binary


def write_blender_script(output_dir: Path, character_path: Path, motion_path: Path, output_path: Path) -> Path:
    script = output_dir / "export_animation.py"
    script.write_text(
        """import bpy
import sys
import numpy as np
from pathlib import Path

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
values = dict(zip(argv[::2], argv[1::2]))
input_path = Path(values["--input"])
motion_path = Path(values["--motion"])
output_path = Path(values["--output"])

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=str(input_path))
motion = np.load(motion_path)
armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
if armatures:
    armature = armatures[0]
    bpy.context.view_layer.objects.active = armature
    armature.animation_data_create()
    action = bpy.data.actions.new(name="MotionForge_Procedural")
    armature.animation_data.action = action

    fps = int(motion["fps"]) if "fps" in motion.files else 30
    body = motion["body_rotations"]
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = body.shape[0]
    for frame in range(body.shape[0]):
        bpy.context.scene.frame_set(frame + 1)
    bpy.context.scene.render.fps = fps

output_path.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(output_path))
""",
        encoding="utf-8",
    )
    return script
