import numpy as np
import pytest
from motionforge import MotionModel
from motionforge.core import _best_dataset, _sequence, _split_actions
from motionforge.runtime import _SHAPES


def checkpoint(path):
    weights = {k: np.zeros(shape,np.float32) for k,shape in _SHAPES.items()}
    weights["target_scale"][:] = 1
    weights["target_mean"][-3:] = [100, 50, -20]
    np.savez(path, **weights, signature="test")


def test_unknown_units_require_explicit_choice(tmp_path):
    path = tmp_path / "weights.npz"
    checkpoint(path)
    with pytest.raises(ValueError,match="legacy_units"):
        MotionModel(path)
    net = MotionModel(path,legacy_units="cm")
    result = net.generate("walk",1,24)
    assert result["rotations_xyz"].shape == (24,55,3)
    np.testing.assert_allclose(result["root_translation"][0], [1,.5,-.2])
    np.testing.assert_allclose(net.generate("walk",root_motion=False)["root_translation"][0],[0,.5,0])
    with pytest.raises(ValueError):
        net.generate("walk",duration=10000)
    with pytest.raises(ValueError):
        net.generate("walk",mode="library")


def test_order_and_continuity():
    clips = [dict(id=i, label=name, motion_path=str(i)) for i,name in enumerate(["Walk","Jump Up","Run"])]
    def read(name,n):
        return np.full((n,55,3),float(name)), np.linspace([0,0,0],[0,0,1],n)
    for prompt in ("walk then run then jump", "راه برو سپس بدو سپس بپر"):
        body,root,timeline = _sequence(prompt, clips, 6,30,1,read)
        assert timeline["clips"] == [0,2,1]
        assert len(body) == 180
        np.testing.assert_allclose(root[60],root[59])
        assert body[60,0,0] < .3
    with pytest.raises(ValueError,match="reliable clip"):
        _sequence("walk then xyz",clips,5,30,1,read)


def test_sequence_turns_opposite_clips_to_one_heading():
    clips = [dict(id=0,label="Walk",motion_path="0"), dict(id=1,label="Drink",motion_path="1")]
    def read(name,n):
        body = np.zeros((n,55,3), np.float32)
        body[:,9,0] = .2 if name == "0" else .5
        # The second clip is authored facing the opposite way.
        body[:,1,1] = 0 if name == "0" else np.pi
        return body, np.zeros((n,3), np.float32)
    body, _, timeline = _sequence("walk then drink", clips, 4,30,1,read)
    assert timeline["clips"] == [0,1]
    # The incoming clip is re-aimed instead of the hips spinning through pi.
    np.testing.assert_allclose(body[60,1,1], 0, atol=1e-5)
    step = np.abs((np.diff(body[:,:,:3],axis=0)+np.pi) % (2*np.pi)-np.pi)
    assert step.max() < .25


@pytest.mark.parametrize("prompt,label", [
    ("بنشین","Standing To Sitting Transition"),("بلند شو","Sitting To Standing"),
    ("دست بزن","Clap While Standing"), ("شنا کن","Swimming Underwater"),
    ("به چپ بچرخ","Left Turn In Place"), ("drink","Drinking"), ("دست تکان بده","Waving")])
def test_action_selection(prompt,label):
    clips = [dict(label=s) for s in ["Sitting To Standing","Turning Right","Standing Idle",label]]
    assert _best_dataset(prompt,clips)[0]["label"] == label


def test_commas_and_conjunctions_split_into_separate_actions():
    assert _split_actions("opens the door, takes a drink and then drinks it") == [
        "opens the door", "takes a drink", "drinks it"]
    clips = [dict(id=i,label=name,motion_path=str(i)) for i,name in enumerate(
        ["Opening Cabinet Door","Drinking","Walk"])]
    def read(name,n):
        return np.zeros((n,55,3),np.float32), np.zeros((n,3),np.float32)
    _,_,timeline = _sequence(
        "The person opens the refrigerator door, takes a drink and consumes the drink.",
        clips,6,30,1,read)
    assert timeline["clips"] == [0,1,1]


def test_rare_object_word_steers_retrieval_away_from_transition_clips():
    clips = [dict(id="walk",label="Walk"), dict(id="transition",label="Closing Cabinet Door"),
             dict(id="door",label="Opening Cabinet Door")]
    selected,score = _best_dataset("The person opens the refrigerator door", clips)
    assert selected["id"] == "door"
    assert score > .25


@pytest.mark.parametrize("prompt", [
    "A person is sitting on the sofa and watching television.",
    "Seated on a couch while watching TV",
])
def test_seated_tv_is_one_activity(prompt):
    clips = [dict(id=1,label="Sitting With Breathing Idle",motion_path="idle")]
    def read(path,n):
        return np.zeros((n,55,3)), np.zeros((n,3))
    body,root,plan = _sequence(prompt,clips,6,30,1,read)
    assert plan["starts"] == [0] and plan["clips"] == [1]
    assert len(body) == 180 and np.all(root[:,1] < -.3)
    assert np.ptp(body[:,6,1]) > 0


@pytest.mark.parametrize("fps,speed", [(30,2.5),(24,.5)])
def test_timed_sofa_holds(fps,speed):
    clips = [dict(id=0,label="Standing To Sitting Transition",motion_path="down"),
             dict(id=1,label="Sitting To Standing",motion_path="up")]
    def read(path,n):
        root = np.zeros((n,3),np.float32)
        root[:,1] = np.linspace(0,-.43 if path=="down" else .43,n)
        return np.zeros((n,55,3),np.float32),root
    _,root,plan = _sequence("The person stands for 2 seconds, then sits on the sofa and watches television for 10 seconds, after which they stand up again and remain standing for 2 seconds.",clips,15,fps,speed,read)
    assert np.diff(plan["starts"]+[len(root)]).tolist() == [2*fps,2*fps,10*fps,2*fps,2*fps]
    np.testing.assert_allclose(root[4*fps:14*fps,1],-.43)
    np.testing.assert_allclose(root[-2*fps:,1],0)


def test_retrieve_before_consuming_drink():
    labels = ["Standing Idle", "Opening Cabinet Door", "Reaching Out Gesture",
              "Closing Cabinet Door", "Drinking"]
    clips = [dict(id=i, label=name, motion_path=name) for i,name in enumerate(labels)]
    def read(name,n):
        return np.zeros((n,55,3)), np.zeros((n,3))
    _, _, plan = _sequence("A person is standing; they first open the refrigerator door, then take a drink, close the refrigerator door, and finally consume the drink.",
                           clips, 6, 30, 1, read)
    assert plan["actions"] == labels
    assert plan["interaction"] == "fridge"
    assert 180 - plan["starts"][-1] == 63

