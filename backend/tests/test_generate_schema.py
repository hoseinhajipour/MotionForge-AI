import unittest
import json
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from pydantic import ValidationError

from backend.schemas.api import GenerateRequest
from backend.api import routes
from backend.database.db import Base, CharacterRecord, ProjectRecord


class GenerateRequestTests(unittest.TestCase):
    def test_motion_speed_defaults_to_double_time(self):
        request = GenerateRequest(character_id="character", prompt="walk")
        self.assertEqual(request.speed, 2.0)

    def test_motion_speed_is_bounded(self):
        for value in (0.49, 2.51):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                GenerateRequest(character_id="character", prompt="walk", speed=value)

    def test_path_points_are_accepted(self):
        request = GenerateRequest(
            character_id="character", prompt="walk",
            path=[{"x": 0.0, "z": 0.0}, {"x": 2.0, "z": 1.5}], path_closed=True,
        )
        self.assertEqual(len(request.path), 2)
        self.assertEqual(request.path[1].z, 1.5)
        self.assertTrue(request.path_closed)

    def test_segments_require_prompt_text(self):
        with self.assertRaises(ValidationError):
            GenerateRequest(
                character_id="character", prompt="walk",
                segments=[{"start": 0.0, "end": 2.0, "prompt": ""}],
            )

    def test_segments_are_bounded(self):
        request = GenerateRequest(
            character_id="character", prompt="walk",
            segments=[{"start": 0.0, "end": 2.0, "prompt": "run"},
                      {"start": 2.0, "end": 4.0, "prompt": "jump"}],
        )
        self.assertEqual([item.prompt for item in request.segments], ["run", "jump"])

def test_fractional_playback_speed_keeps_sample_fps(tmp_path, monkeypatch):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)
    root = tmp_path
    character_path = root / "dummy.glb"
    character_path.write_bytes(b"stub")
    with session() as db:
        db.add(CharacterRecord(id="c", name="c", source_format="glb",
            file_path=str(character_path), manifest_json=json.dumps({})))
        db.add(ProjectRecord(id="p", character_id="c", name="Test"))
        db.commit()
    monkeypatch.setattr(routes, "SessionLocal", session)
    monkeypatch.setattr(routes, "DATA_DIR", root)
    monkeypatch.setattr(routes, "_dataset_payload", lambda records: [])
    monkeypatch.setattr(routes, "has_facial_animation_data", lambda manifest: False)
    body = np.zeros((48, 55, 6), np.float32)
    mock_motion = {"body_rotations": body, "root_translation": np.zeros((48,3), np.float32),
        "facial_weights": np.zeros((48,0), np.float32),
        "canonical_joints": np.asarray([f"j{i}" for i in range(55)]),
        "face_channels": np.asarray([], dtype="U1")}
    monkeypatch.setattr(routes, "_generate_single",
        lambda *args: (mock_motion, "gen2", None, None, 24))
    monkeypatch.setattr(routes, "_save_motion",
        lambda db, character, motion, metadata, constraints: metadata)
    result = routes.generate_animation(GenerateRequest(
        character_id="c", project_id="p", prompt="walk", duration=2,
        fps=24, speed=1.3, facial_animation=False, constraints=False))
    assert result["fps"] == 24
    assert result["speed"] == 1.3
    assert result["duration"] == pytest.approx(48 / 24 / 1.3)


if __name__ == "__main__":
    unittest.main()
