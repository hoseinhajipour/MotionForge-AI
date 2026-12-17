"""Package a local release with a validated model, examples and optional bank."""
from pathlib import Path
import hashlib
import json
from shutil import copyfile
from zipfile import ZipFile, ZIP_STORED
from motionforge import CANONICAL_JOINTS, MotionModel

def package():
    folder = Path("storage/portable")
    model = MotionModel(folder/"motion_model.npz",folder/"clips.zip")
    for src in ("docs/portable.md","docs/model-audit.json","tools/demo.py"):
        copyfile(src, folder/Path(src).name)
    report = json.loads((folder/"model-audit.json").read_text())
    if report["signature"] != model.signature:
        raise ValueError("Re-run the model audit for this checkpoint.")
    names = ["motionforge_local-1.1.0-py3-none-any.whl","motion_model.npz","motion.onnx",
             "clips.zip","portable.md","demo.py","example.npz","model-audit.json"]
    manifest = dict(schema="motionforge.motion.v1", sdk="1.1.0", tokenizer=model.version,
                    signature=model.signature, clip_count=len(model.clips), joints=CANONICAL_JOINTS,
                    input="features: float32[T,105]", opset=17, up="Y",
                    outputs={"rotations_xyz":"float32[T,55,3] bind-relative intrinsic XYZ radians",
                             "root_translation":"float32[T,3] metres"},
                    sha256={})
    for name in names:
        digest = hashlib.sha256()
        with (folder/name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024),b""):
                digest.update(chunk)
        manifest["sha256"][name] = digest.hexdigest()
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    with ZipFile(folder.parent/"MotionForge-Local-1.1.zip","w",ZIP_STORED) as out:
        for name in names+["manifest.json"]:
            out.write(folder/name,name)

if __name__ == "__main__":
    package()

