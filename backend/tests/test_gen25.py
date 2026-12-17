import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from backend.services.gen25 import features, rotations, WIDTH, quality, SCHEMA, refine, network
from backend.services.plan_gen25 import plan, sample
from motionforge.core import dataset_signature
from motionforge.gen2 import MAIN


def test_six_d_rotation_and_short_arc():
    body = np.zeros((2,55,3))
    body[:,1,1] = np.deg2rad([179,-179])
    root = np.zeros((2,3))
    six = features(body,root,30)
    ref = Rotation.from_euler("XYZ",body[:,MAIN].reshape(-1,3))
    assert (rotations(six[:,:WIDTH]).inv()*ref).magnitude().max()<1e-6
    result,xyz = sample(body,root,13)
    assert Rotation.from_euler("XYZ",result[6,1]).magnitude()==pytest.approx(np.pi)
    assert quality(result,xyz,30)["hip_peak"]<.1


def test_variable_windows_and_exact_holds(tmp_path):
    path = tmp_path/"walk.npz"
    body = np.zeros((31,55,3),np.float32)
    body[:,47,0] = np.sin(np.linspace(0,2*np.pi,31))
    root = np.zeros((31,3),np.float32)
    root[:,2] = np.linspace(0,1,31)
    np.savez(path,body_rotations=body,root_translation=root,root_translation_units="meters")
    data = [dict(id=i,label=name,motion_path=path,source_fps=30,created_at="now")
            for i,name in enumerate(["Normal Walk","Waving","Standing Idle"])]
    pose,xyz,timeline = plan("walk for 2 seconds then wave for 3 seconds",data,4,30,2,False)
    assert len(pose)==150 and timeline["starts"]==[0,60]
    assert timeline["playback_speed"]==1
    assert np.isfinite(xyz).all()
    pytest.importorskip("torch")
    weights = tmp_path/"net.npz"
    np.savez(weights,schema=SCHEMA,signature=dataset_signature(data),
             **{k:v.numpy() for k,v in network().state_dict().items()})
    for n in (1,17,150):
        prob = refine(weights,data,"walk",pose[:n].copy(),xyz[:n].copy(),30)
        assert prob.shape==(n,2) and np.all((prob>=0)&(prob<=1))
    with pytest.raises(ValueError,match="Update"):
        refine(weights,data[:-1],"walk",pose,xyz,30)


def test_ik_keeps_route(tmp_path):
    from test_rig import make_rig
    from rigging.constraints import constrain
    rig = tmp_path/"test.glb"
    make_rig(rig)
    root = np.zeros((15,3),np.float32)
    root[:,0] = np.linspace(0,.05,15)
    motion = dict(body_rotations=np.zeros((15,55,6)),root_translation=root.copy(),
                  contact_probability=np.ones((15,2)))
    report = constrain(motion,rig,30,preserve_trajectory=True)
    np.testing.assert_array_equal(motion["root_translation"][:,0],root[:,0])
    assert report["ik"]["left"]["after_mps"]<report["ik"]["left"]["before_mps"]
