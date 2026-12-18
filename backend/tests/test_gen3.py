import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from backend.services.gen3 import features, rotations, WIDTH, quality, SCHEMA, refine, network
from backend.services.plan_gen3 import plan, sample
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


def test_gen3_bakes_arm_swing_without_moving_feet(monkeypatch):
    from backend.services import gen3_pose
    nodes = []
    def add(name, offset, parent=None):
        i = len(nodes)
        nodes.append(dict(name="mixamorig:"+name, translation=offset, children=[]))
        if parent is not None:
            nodes[parent]["children"].append(i)
        return i
    hips = add("hips",[0,1,0])
    chest = hips
    for joint in ("spine","spine1","spine2","neck"):
        chest = add(joint,[0,.12,0],chest)
    for side,sign in (("left",1),("right",-1)):
        arm = add(side+"shoulder",[sign*.1,0,0],chest)
        for joint in ("arm","forearm","hand"):
            arm = add(side+joint,[sign*.23,0,0],arm)
        leg = add(side+"upleg",[sign*.1,0,0],hips)
        leg = add(side+"leg",[0,-.46,0],leg)
        add(side+"foot",[0,-.46,0],leg)
    monkeypatch.setattr(gen3_pose,"_read_glb_json",lambda _:dict(nodes=nodes))
    idx = gen3_pose.J.index
    pose = np.zeros((60,len(gen3_pose.J),6))
    pose[:,idx("left_upper_leg"),0] = np.sin(np.arange(60)*.15)*.45
    before = pose.copy()
    motion = dict(body_rotations=pose,root_translation=np.zeros((60,3)))
    gen3_pose.articulate(motion,None,dict(actions=["Normal Walk","Standing Idle"],starts=[0,40]),30)
    assert np.isfinite(pose).all()
    assert np.std(pose[:40,idx("chest"),1]) > .001
    assert np.max(abs(pose[:40,idx("left_upper_arm")])) > .5
    np.testing.assert_allclose(pose[40:],before[40:])
    np.testing.assert_allclose(pose[:,idx("left_upper_leg")],before[:,idx("left_upper_leg")])

    # Check that the learned path works independently of teacher IK.
    torch = pytest.importorskip("torch")
    from backend.services.gen3 import upper_head, learned_pose
    net = network().eval()
    head = upper_head().eval()
    with torch.no_grad():
        for param in head.parameters():
            param.zero_()
        head[-1].bias[0] = .1
    object.__setattr__(net,"pose_head",head)
    net.pose_scale = np.ones(30)
    monkeypatch.setattr(gen3_pose,"articulate",lambda *args: pytest.fail("teacher ran"))
    motion["body_rotations"] = before.copy()
    learned_pose(net,motion,dict(actions=["Normal Walk","Standing Idle"],starts=[0,40]),30,None)
    np.testing.assert_allclose(motion["body_rotations"][:30,2,0],.1,atol=1e-6)
    np.testing.assert_array_equal(motion["body_rotations"][40:],before[40:])
