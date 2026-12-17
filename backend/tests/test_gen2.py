import numpy as np
import pytest
from motionforge.gen2 import Gen2, tokenize, words, STEPS, DIM
from backend.services.train_gen2 import prepare
from rigging.canonical_skeleton import CANONICAL_JOINTS


def test_tokenizer_uses_joint_distances():
    centres=np.zeros((2,DIM),np.float32)
    centres[1,3]=1
    inp=centres[::-1].copy()
    inp[:, -1]=999
    np.testing.assert_array_equal(tokenize(inp,centres),[1,0])
    assert words("standing to sitting")!=words("sitting to standing")
    assert words("walk")==words("راه برو")


def test_same_label_or_duplicate_pose_stays_in_one_split(tmp_path):
    data=[]
    for i in range(20):
        path=tmp_path/f"{i}.npz"
        body=np.zeros((6,len(CANONICAL_JOINTS),6), np.float32)
        body[:,1,0]=max(i,1)/40
        np.savez(path,body_rotations=body,root_translation=np.zeros((6,3)))
        data.append(dict(label="same" if i in (1,2) else f"action{i}",motion_path=path))
    _,train,val,test=prepare(data,lambda *a:None)
    assert all(mask.any() for mask in (train,val,test))
    for mask in (train,val,test):
        assert mask[0]==mask[1]==mask[2]
    np.testing.assert_array_equal(train.astype(int)+val+test,1)


def test_tiny_model_end_to_end(tmp_path):
    pytest.importorskip("torch")
    from backend.services.train_gen2 import train
    data=[]
    for i in range(18):
        path=tmp_path/f"{i}.npz"
        body=np.zeros((10,len(CANONICAL_JOINTS),6),np.float32)
        body[:,1,0]=np.sin(np.arange(10)*.2)*i*.02
        np.savez(path,body_rotations=body,root_translation=np.zeros((10,3)))
        data.append(dict(id=i,created_at=str(i),label=f"walk {i}",motion_path=str(path)))
    model=tmp_path/"test.npz"
    report=train(data,model,lambda *a:None,epochs=1)
    assert report["test_count"]>0
    net=Gen2(model)
    with pytest.raises(ValueError,match="Dataset changed"):
        Gen2(model,signature="other")
    with pytest.raises(ValueError,match="known"):
        net.generate("qqxyz")
    a=net.generate("walk",1,30)
    assert a["rotations_xyz"].shape==(30,55,3)
    assert np.isfinite(a["rotations_xyz"]).all()
    np.testing.assert_allclose(a["root_translation"][0],0,atol=1e-5)
    b=net.generate("walk then walk",2,30)
    assert len(b["root_translation"])==60
    slow=net.compose("walk then walk",2,30,.5)
    fast=net.compose("walk then walk",2,30,2.)
    assert slow[0].shape==fast[0].shape==(60,55,3)
    np.testing.assert_array_equal(slow[0],fast[0])
    np.testing.assert_array_equal(slow[1],fast[1])
    guide=np.zeros((STEPS,55,3),np.float32)
    guide[:,1,0]=np.linspace(0,.3,STEPS)
    out=net.generate("walk",1,STEPS,reference=(guide,np.zeros((STEPS,3),np.float32)))
    np.testing.assert_allclose(out["rotations_xyz"][::2],guide[::2],atol=1e-6)

    # Even a noisy decoder cannot inject vertical oscillation into a clean guide.
    root = np.zeros((65,3), np.float32)
    root[:,1] = .4 * np.sin(np.linspace(0, np.pi, len(root)))
    pose = np.zeros((65,55,3), np.float32)
    pose[:,1,0] = np.linspace(0,.3,len(root))
    result, trajectory = net.guided("walk", len(root), (pose,root))
    np.testing.assert_allclose(trajectory, root, atol=1e-6)
    assert np.abs(result[:,1,0] - pose[:,1,0]).max() < .005

