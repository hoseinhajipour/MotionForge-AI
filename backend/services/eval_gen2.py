"""Evaluate without fitting or selecting on the test set."""
import numpy as np
from motionforge.gen2 import MAIN, STEPS
from scipy.spatial.transform import Rotation


def evaluate(path,data,frames,test):
    from motionforge.gen2 import Gen2
    net = Gen2(path)
    errors, roots, speeds, angular_accels, root_accels = [],[],[],[],[]
    unknown = 0
    for i in np.flatnonzero(test):
        label = data[i]["label"]
        body,root = net.predict(label,STEPS,allow_unknown=True)
        if not net.text(label).any():
            unknown += 1
        ref = frames[i,:,:-3].reshape(STEPS,-1,3)
        a,b = [Rotation.from_euler("XYZ",x[:,MAIN].reshape(-1,3)) for x in (ref,body)]
        errors.append(np.degrees((a.inv()*b).magnitude()).mean())
        roots.append(np.linalg.norm(root-frames[i,:,-3:],axis=-1).mean())
        speeds.append(np.mean(np.abs(np.diff(body[:,MAIN],axis=0))))
        delta = (np.diff(body[:,MAIN], axis=0) + np.pi) % (2*np.pi) - np.pi
        angular_accels.append(np.mean(np.abs(np.diff(delta, axis=0))))
        root_accels.append(np.mean(np.abs(np.diff(root, n=2, axis=0))))
    if not np.isfinite(errors+roots+speeds+angular_accels+root_accels).all():
        raise ValueError("Non-finite test predictions")
    return dict(test_count=len(errors),steps=STEPS,unknown=unknown,mean_angle_deg=float(np.mean(errors)),
                median_angle_deg=float(np.median(errors)),root_error_m=float(np.mean(roots)),
                mean_frame_change_rad=float(np.mean(speeds)),
                mean_angular_acceleration_rad=float(np.mean(angular_accels)),
                mean_root_acceleration_m=float(np.mean(root_accels)))

