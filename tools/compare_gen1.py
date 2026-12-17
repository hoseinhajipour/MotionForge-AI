"""Fit a temporary v1 baseline with the same held-out groups as Gen 2."""
import tempfile, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from tools.audit_model import records
from backend.services.local_motion_model import train_local_model,dataset_signature
from backend.services.train_gen2 import prepare
from motionforge.gen2 import MAIN, STEPS
from motionforge.runtime import MotionModel

if __name__=="__main__":
    data=records()
    frames,tr,_,test=prepare(data,lambda *a:None)
    group=[data[i] for i in np.flatnonzero(tr)]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"baseline.npz"
        train_local_model(group,path,dataset_signature(group))
        net=MotionModel(path)
        angles,roots=[],[]
        for i in np.flatnonzero(test):
            output=net.generate(data[i]["label"],1,STEPS)
            ref=frames[i,:,:-3].reshape(STEPS,-1,3)
            a,b=[Rotation.from_euler("XYZ",x[:,MAIN].reshape(-1,3)) for x in (ref,output["rotations_xyz"])]
            angles.append(np.degrees((a.inv()*b).magnitude()).mean())
            roots.append(np.linalg.norm(output["root_translation"]-frames[i,:,-3:],axis=-1).mean())
        report=dict(signature=dataset_signature(data),train_count=len(group),test_count=len(angles),
                    mean_angle_deg=float(np.mean(angles)),root_error_m=float(np.mean(roots)))
        print(report)
        Path("docs/gen1-holdout.json").write_text(json.dumps(report,indent=2),encoding="utf-8")

