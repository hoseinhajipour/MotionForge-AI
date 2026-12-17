"""Build the optional local clip bank. Run from the project root."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from tools.audit_model import records, LOCAL_MODEL_PATH, dataset_signature, _read_clip
from motionforge.runtime import load_weights


def build(path):
    data = records()
    sig = dataset_signature(data)
    load_weights(LOCAL_MODEL_PATH, sig)
    clips = []
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for i, record in enumerate(data):
            name = f"{i}.npy"
            with np.load(record["motion_path"], allow_pickle=False) as src:
                n = len(src["root_translation"])
            body, root = _read_clip(record["motion_path"], n)
            packed = np.concatenate((body.reshape(n,-1), root), axis=1)
            buf = BytesIO()
            np.save(buf, packed, allow_pickle=False)
            archive.writestr(name, buf.getvalue())
            clips.append(dict(id=str(i), label=record["label"], motion_path=name))
        archive.writestr("index.json", json.dumps(dict(schema="motionforge.bank.v1",
                                                       signature=sig, clips=clips)))
    temp.replace(path)
    print(len(clips), path.stat().st_size)


if __name__ == "__main__":
    build(Path("storage/portable/clips.zip"))

