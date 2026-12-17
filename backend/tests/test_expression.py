import numpy as np
import pytest

from animation.expression import express_body, POSES, STYLES, INDEX
from animation.procedural import generate_procedural_motion


def example():
    return {"body_rotations":np.zeros((120,len(INDEX),6), np.float32),
            "root_translation":np.zeros((120,3), np.float32)}


def test_neutral_realistic_and_zero_intensity_preserve_source():
    for mood, strength in [("Neutral",1),("Happy",0)]:
        motion = example()
        motion["body_rotations"][:,INDEX["head"],0] = .12
        before = motion["body_rotations"].copy()
        express_body(motion,mood,strength,"realistic",30)
        np.testing.assert_array_equal(motion["body_rotations"],before)


@pytest.mark.parametrize("mood", POSES)
def test_body_and_face_profiles(mood):
    motion = example()
    express_body(motion,mood,1,"realistic",30)
    assert np.abs(motion["body_rotations"][:,INDEX["head"]]).max() > .04
    for name,i in INDEX.items():
        if "leg" in name or "foot" in name or name[-1].isdigit() or name in {"hips","root"}:
            assert not motion["body_rotations"][:,i].any()
    face = generate_procedural_motion("idle",4,30,mood,1,"cartoon",False,True,False,False,False,0)
    assert not face["body_rotations"].any()
    assert face["facial_weights"][:,0].max()>0
    assert np.all((face["facial_weights"]>=0)&(face["facial_weights"]<=1))


def test_styles_change_stationary_pose_and_preserve_hold():
    seen = set()
    for style in STYLES:
        motion = example()
        express_body(motion,"Neutral",1,style,30,{"seated":30,"drink":90})
        body = motion["body_rotations"]
        assert np.ptp(body[30:91],axis=0).max()==0
        assert not motion["root_translation"].any()
        seen.add(body.tobytes())
    assert len(seen)==len(STYLES)


def test_loop_and_intensity():
    samples=[]
    for strength in [.5,1.]:
        motion=example()
        express_body(motion,"Sad",strength,"realistic",30,loop=True)
        body=motion["body_rotations"]
        np.testing.assert_array_equal(body[0], body[-1])
        samples.append(body)
    np.testing.assert_allclose(samples[0]*2,samples[1])

