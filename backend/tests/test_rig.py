import json
import struct
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.api import routes
from backend.database.db import Base, CharacterRecord, ProjectRecord
from backend.schemas.api import GenerateRequest, PoseEdit
from backend.services.local_motion_model import _normalized_limits, _pose_error
from rigging.constraints import apply_keys, constrain
from rigging.canonical_skeleton import CANONICAL_JOINTS


def test_training_penalty_respects_units_and_root():
    size = 3 * len(CANONICAL_JOINTS) + 3
    mean = np.zeros(size, np.float32)
    scale = np.full(size, .5, np.float32)
    prediction = np.zeros((1, size), np.float32)
    knee = CANONICAL_JOINTS.index("right_lower_leg") * 3
    prediction[0, knee] = 1
    prediction[0, -1] = 100
    error = _pose_error(prediction, prediction, _normalized_limits(mean, scale))
    assert error[0, knee] > 0
    assert np.count_nonzero(error) == 1


def make_rig(path):
    nodes = [{"name": "mixamorig:Hips", "children": [1, 5]}]
    for side in ("Left", "Right"):
        for name in ("UpLeg", "Leg", "Foot", "ToeBase"):
            children = [] if name == "ToeBase" else [len(nodes)+1]
            nodes.append(dict(name="mixamorig:" + side + name,
                              translation=[0, -0.25, 0], children=children))
    data = json.dumps(dict(nodes=nodes, skins=[dict(joints=list(range(9)))])).encode()
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20+len(data), len(data), 0x4E4F534A) + data)


def test_floor_preserves_jump_and_limits_knee(tmp_path):
    path = tmp_path / "rig.glb"
    make_rig(path)
    body = np.zeros((3, len(CANONICAL_JOINTS), 6), np.float32)
    root = np.zeros((3, 3), np.float32)
    root[:, 1] = [-.12, .35, 0]
    knee = CANONICAL_JOINTS.index("left_lower_leg")
    body[2, knee, 0] = 2
    motion = dict(body_rotations=body, root_translation=root)
    result = constrain(motion, path, 30)
    assert result["limited_frames"] == 1
    assert np.degrees(body[2, knee, 0]) == pytest.approx(5)
    np.testing.assert_allclose(root[:, 1], [0, .35, 0], atol=1e-6)
    assert motion["foot_contacts"][0].all()
    assert not motion["foot_contacts"][1].any()


def test_stance_contacts_lock_horizontal_root_drift(tmp_path):
    path = tmp_path / "rig.glb"
    make_rig(path)
    body = np.zeros((4, len(CANONICAL_JOINTS), 6), np.float32)
    root = np.zeros((4, 3), np.float32)
    root[:, 0] = [0, .1, .2, .3]
    root[:, 1] = .01
    motion = dict(body_rotations=body, root_translation=root)
    constrain(motion, path, 30)
    # Both feet remain in stance for this neutral rig; horizontal drift stops.
    np.testing.assert_allclose(root[:, 0], 0, atol=1e-6)
    np.testing.assert_allclose(root[:, 2], 0, atol=1e-6)
    assert motion["foot_contacts"].all()


def test_authored_trajectory_survives_double_support(tmp_path):
    path = tmp_path / "rig.glb"
    make_rig(path)
    root = np.zeros((30,3), np.float32)
    root[:,2] = np.linspace(0,1,30)
    expected = root.copy()
    constrain(dict(body_rotations=np.zeros((30,55,6)), root_translation=root),
              path, 30, preserve_trajectory=True)
    np.testing.assert_allclose(root, expected)


def test_save_pose_copy(tmp_path, monkeypatch):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)
    monkeypatch.setattr(routes, "SessionLocal", session)
    monkeypatch.setattr(routes, "DATA_DIR", tmp_path)
    path = tmp_path / "model.glb"
    make_rig(path)
    with session() as db:
        db.add(CharacterRecord(id="c", name="c", source_format="glb",
                               file_path=str(path), manifest_json="{}"))
        db.add(ProjectRecord(id="p", character_id="c", name="Test"))
        db.commit()
    base = routes.generate_animation(GenerateRequest(character_id="c", project_id="p",
        prompt="Bind pose", bind_pose=True, duration=1, fps=30, speed=1, facial_animation=False))
    edit = PoseEdit(keys=[dict(frame=f, joint="head", degrees=[0, v, 0])
                          for f, v in [(0, 0), (20, 40)]])
    copy = routes.edit_pose(base["id"], edit)
    assert copy["id"] != base["id"]
    assert copy["contacts"] is not None
    j = CANONICAL_JOINTS.index("head")
    assert routes.get_animation(base["id"])["body_rotations"][10][j][1] == 0
    assert np.degrees(routes.get_animation(copy["id"])["body_rotations"][10][j][1]) == pytest.approx(20)
    edit.keys[0].degrees = (0, 200, 0)
    with pytest.raises(ValueError):
        apply_keys(dict(body_rotations=np.zeros((30, 55, 6)), canonical_joints=CANONICAL_JOINTS), edit.keys)
