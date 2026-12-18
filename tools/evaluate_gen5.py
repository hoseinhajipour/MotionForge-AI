"""Check whether the generated poses reproduce any normalized source sequence."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from backend.services.local_motion_model import _read_clip
from tools.audit_model import records
from motionforge.gen2 import MAIN
from motionforge.gen5 import Gen5

def quat(b):
    frame=np.linspace(0,len(b)-1,48).round().astype(int)
    return Rotation.from_euler("XYZ",b[frame][:,MAIN,:3].reshape(-1,3)).as_quat()

prompts=["walk while waving","walk backward while saluting","walk left while cheering"]
net=Gen5(Path("storage/local_model/gen5.npz"))
data=records()
samples=np.stack([quat(net.generate(p,4,30,5)[0]) for p in prompts])
def distance(item):
    q=quat(_read_clip(item["motion_path"])[0])
    similarity=np.abs((samples*q).sum(-1)).clip(0,1)
    return np.degrees(2*np.arccos(similarity)).mean(axis=1)
with ThreadPoolExecutor(6) as pool:
    distances=np.stack(list(pool.map(distance,data)))
report=dict(sources=len(data),description="Nearest full clip by mean joint angular distance in degrees, 48 normalized samples, 22 joints. No phase search.",
            comparisons=[dict(prompt=p,nearest=data[distances[:,i].argmin()]["label"],degrees=float(distances[:,i].min())) for i,p in enumerate(prompts)])
Path("docs/gen5-evaluation.json").write_text(json.dumps(report,indent=2))
print(report)
