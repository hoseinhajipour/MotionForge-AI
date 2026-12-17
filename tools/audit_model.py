"""Read-only assessment of the installed checkpoint on its own training labels."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from backend.api.routes import SessionLocal, MotionDatasetRecord, _dataset_payload, LOCAL_MODEL_PATH
from backend.services.local_motion_model import _read_clip, _predict, dataset_signature
from rigging.canonical_skeleton import CANONICAL_JOINTS

def records():
    with SessionLocal() as db:
        return _dataset_payload(db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at).all())

def audit():
    data = records()
    sig = dataset_signature(data)
    with np.load(LOCAL_MODEL_PATH, allow_pickle=False) as net:
        assert net["signature"].item() == sig
        version = int(net.get("format_version", 1))
        count = sum(net[k].size for k in ("w1","w2","b1","b2"))
    joints = [i for i,j in enumerate(CANONICAL_JOINTS) if j not in ("root","left_shoulder","right_shoulder")
              and not j[-1].isdigit()]
    rows = []
    units = {}
    for item in data:
        with np.load(item["motion_path"], allow_pickle=False) as d:
            unit = str(d.get("root_translation_units", "legacy-centimeters"))
            units[unit] = units.get(unit,0)+1
        ref, root = _read_clip(item["motion_path"],64)
        pred, xyz = _predict(LOCAL_MODEL_PATH,sig,item["label"],64)
        a,b = [Rotation.from_euler("XYZ",x[:,joints].reshape(-1,3)) for x in (ref,pred)]
        angle = np.degrees((a.inv()*b).magnitude()).mean()
        pos = np.linalg.norm(root-xyz, axis=1).mean()
        rows.append((float(angle),float(pos),item["label"]))
    errors = np.array([r[:2] for r in rows])
    result = dict(version=version, signature=sig, parameters=count, clips=len(rows), units=units,
                  distinct_labels=len(set(r[2] for r in rows)), joints=[CANONICAL_JOINTS[i] for i in joints],
                  frames_per_clip=64, split="training reconstruction, not held-out",
                  mean_rotation_deg=errors[:,0].mean(), mean_root_error_m=errors[:,1].mean(),
                  median_rotation_deg=np.median(errors[:,0]), p90_rotation_deg=np.percentile(errors[:,0],90),
                  worst=sorted(rows,reverse=True)[:5])
    print(json.dumps(result, indent=2))
    Path("docs/model-audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__ == "__main__":
    audit()

