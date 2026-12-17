"""Run smoke tests outside the project using the released wheel."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np


def verify():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        with ZipFile("storage/MotionForge-Local-1.1.zip") as archive:
            archive.extractall(folder)
        manifest = json.loads((folder/"manifest.json").read_text())
        for name, expected in manifest["sha256"].items():
            digest = hashlib.sha256()
            with (folder/name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024*1024),b""):
                    digest.update(chunk)
            assert digest.hexdigest() == expected
        env = dict(os.environ, PYTHONPATH=str(next(folder.glob("*.whl"))))
        for prompt, mode, source in [("walk then run then jump","library","sequence"),
                                      ("walk","neural","neural"),("بنشین","auto","library")]:
            name = mode+".npz"
            subprocess.run([sys.executable,"demo.py",prompt,"--mode",mode,"--output",name],
                           cwd=temp,env=env,check=True)
            with np.load(folder/name, allow_pickle=False) as motion:
                assert motion["source"].item() == source
                assert motion["rotations_xyz"].shape == (120,55,3)
                assert np.isfinite(motion["root_translation"]).all()


if __name__ == "__main__":
    verify()
