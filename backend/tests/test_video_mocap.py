import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.api.routes import _mocap_job_payload
from backend.database.db import MotionCaptureJobRecord
from backend.services.local_motion_model import _read_clip
from backend.services.video_mocap import (
    LANDMARK_COUNT,
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    _rotation_between,
    build_clip,
    retarget_landmarks,
    save_clip,
    to_character_frame,
)
from rigging.canonical_skeleton import CANONICAL_JOINTS

_ROOT_INDEX = CANONICAL_JOINTS.index("root")
_LEFT_UPPER_ARM = CANONICAL_JOINTS.index("left_upper_arm")


def character_t_pose() -> np.ndarray:
    """A rest (T-pose) in the character frame: X right, Y up, Z forward."""
    points = np.zeros((LANDMARK_COUNT, 3), np.float64)
    points[LEFT_HIP] = (0.0, 1.0, 0.0)
    points[RIGHT_HIP] = (0.1, 1.0, 0.0)
    shoulder_center = np.array([0.05, 1.5, 0.0])
    points[LEFT_SHOULDER] = shoulder_center + (0.2, 0.0, 0.0)
    points[RIGHT_SHOULDER] = shoulder_center + (-0.2, 0.0, 0.0)
    points[LEFT_ELBOW] = points[LEFT_SHOULDER] + (0.3, 0.0, 0.0)
    points[LEFT_WRIST] = points[LEFT_ELBOW] + (0.3, 0.0, 0.0)
    points[LEFT_INDEX] = points[LEFT_WRIST] + (0.1, 0.0, 0.0)
    points[RIGHT_ELBOW] = points[RIGHT_SHOULDER] + (-0.3, 0.0, 0.0)
    points[RIGHT_WRIST] = points[RIGHT_ELBOW] + (-0.3, 0.0, 0.0)
    points[RIGHT_INDEX] = points[RIGHT_WRIST] + (-0.1, 0.0, 0.0)
    points[LEFT_KNEE] = points[LEFT_HIP] + (0.0, -0.4, 0.0)
    points[RIGHT_KNEE] = points[RIGHT_HIP] + (0.0, -0.4, 0.0)
    points[LEFT_ANKLE] = points[LEFT_KNEE] + (0.0, -0.4, 0.0)
    points[RIGHT_ANKLE] = points[RIGHT_KNEE] + (0.0, -0.4, 0.0)
    points[LEFT_FOOT_INDEX] = points[LEFT_ANKLE] + (0.0, 0.0, 0.2)
    points[RIGHT_FOOT_INDEX] = points[RIGHT_ANKLE] + (0.0, 0.0, 0.2)
    head_center = shoulder_center + (0.0, 0.25, 0.0)
    points[LEFT_EAR] = head_center
    points[RIGHT_EAR] = head_center
    return points


def mediapipe_t_pose() -> np.ndarray:
    """The same rest pose expressed the way MediaPipe reports it (y down)."""
    return to_character_frame(character_t_pose())


class RotationTests(unittest.TestCase):
    def test_rotation_maps_source_onto_target(self):
        pairs = [
            ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ]
        for source, target in pairs:
            rotation = _rotation_between(np.array(source), np.array(target))
            self.assertTrue(
                np.allclose(rotation.apply(source), target, atol=1e-6),
                f"{source} -> {target}",
            )

    def test_rotation_handles_antiparallel_vectors(self):
        rotation = _rotation_between(
            np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])
        )
        self.assertTrue(np.allclose(rotation.apply([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-6))
        self.assertTrue(np.isfinite(rotation.as_quat()).all())

    def test_rotation_broadcasts_over_frames(self):
        source = np.array([[0.0, 1.0, 0.0]] * 4)
        target = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        rotation = _rotation_between(source, target)
        self.assertEqual(len(rotation), 4)
        self.assertTrue(np.allclose(rotation.apply(source), target, atol=1e-6))


class RetargetTests(unittest.TestCase):
    def test_character_frame_flips_vertical_axis(self):
        raw = character_t_pose()
        converted = to_character_frame(raw)
        self.assertTrue(np.allclose(converted[:, 1], -raw[:, 1]))
        self.assertTrue(np.allclose(converted[:, [0, 2]], raw[:, [0, 2]]))

    def test_rest_pose_keeps_every_joint_at_rest(self):
        frames = np.stack([character_t_pose()] * 3, axis=0)
        body, root = retarget_landmarks(frames)
        self.assertEqual(body.shape, (3, len(CANONICAL_JOINTS), 3))
        self.assertTrue(np.isfinite(body).all())
        # Only the root yaw aligns the clip to +Z; every other joint stays at rest.
        others = np.delete(body, _ROOT_INDEX, axis=1)
        self.assertLess(float(np.abs(others).max()), 1e-4)
        self.assertAlmostEqual(abs(float(body[0, _ROOT_INDEX, 1])), np.pi, places=3)
        self.assertTrue(np.allclose(root, 0.0, atol=1e-6))

    def test_raised_arm_produces_rotation(self):
        rest = character_t_pose()
        raised = character_t_pose()
        raised[LEFT_ELBOW] = raised[LEFT_SHOULDER] + (0.0, 0.3, 0.0)
        raised[LEFT_WRIST] = raised[LEFT_ELBOW] + (0.0, 0.3, 0.0)
        raised[LEFT_INDEX] = raised[LEFT_WRIST] + (0.0, 0.1, 0.0)
        body, _ = retarget_landmarks(np.stack([rest, raised], axis=0))
        self.assertTrue(np.isfinite(body).all())
        moved = np.abs(body[1, _LEFT_UPPER_ARM] - body[0, _LEFT_UPPER_ARM]).max()
        self.assertGreater(moved, 0.5)
        still = np.abs(body[1, _ROOT_INDEX] - body[0, _ROOT_INDEX]).max()
        self.assertLess(still, 1e-4)

    def test_rejects_bad_shape_and_short_clip(self):
        with self.assertRaises(ValueError):
            retarget_landmarks(np.zeros((4, 10, 3)))
        with self.assertRaises(ValueError):
            retarget_landmarks(np.zeros((1, LANDMARK_COUNT, 3)))


class ClipTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _tracked_clip(self, frames=30):
        landmarks = np.zeros((frames, LANDMARK_COUNT, 3), np.float32)
        confidence = np.ones((frames, LANDMARK_COUNT), np.float32)
        for index in range(frames):
            pose = mediapipe_t_pose()
            pose[LEFT_ELBOW, 1] -= 0.3 * np.sin(index / 3.0)  # y down: subtract lifts the arm
            landmarks[index] = pose
        confidence[7] = 0.0  # a dropped detection must be interpolated, not left at zero
        return landmarks, confidence

    def test_build_clip_is_finite_and_full_length(self):
        landmarks, confidence = self._tracked_clip()
        body, root = build_clip(landmarks, confidence, 30.0)
        self.assertEqual(body.shape, (30, len(CANONICAL_JOINTS), 3))
        self.assertEqual(root.shape, (30, 3))
        self.assertTrue(np.isfinite(body).all())
        self.assertTrue(np.isfinite(root).all())
        self.assertLessEqual(float(np.abs(body[..., :3]).max()), np.pi + 1e-6)

    def test_saved_clip_round_trips_through_the_training_reader(self):
        landmarks, confidence = self._tracked_clip()
        body, root = build_clip(landmarks, confidence, 30.0)
        path = self.root / "captured.npz"
        save_clip(path, body, root)
        read_body, read_root = _read_clip(path, 16)
        self.assertEqual(read_body.shape, (16, len(CANONICAL_JOINTS), 3))
        self.assertEqual(read_root.shape, (16, 3))
        self.assertTrue(np.isfinite(read_body).all())
        self.assertTrue(np.isfinite(read_root).all())


class JobPayloadTests(unittest.TestCase):
    def test_payload_exposes_description_and_dataset_ids(self):
        job = MotionCaptureJobRecord(
            id="job-1",
            filename="walk.mp4",
            label="walking",
            description="a person walking forward",
            source_fps=30.0,
            status="done",
            progress=1.0,
            message="Motion captured",
            dataset_ids='["clip-1", "clip-2"]',
            frame_count=120,
            device="GPU",
            created_at=datetime(2026, 1, 1, 12, 0, 0),
            updated_at=datetime(2026, 1, 1, 12, 0, 5),
        )
        payload = _mocap_job_payload(job)
        self.assertEqual(payload["description"], "a person walking forward")
        self.assertEqual(payload["dataset_ids"], ["clip-1", "clip-2"])
        self.assertEqual(payload["device"], "GPU")
        self.assertEqual(payload["frame_count"], 120)

    def test_payload_defaults_empty_dataset_ids(self):
        job = MotionCaptureJobRecord(
            id="job-2",
            filename="run.mp4",
            label="running",
            source_fps=24.0,
            status="queued",
            created_at=datetime(2026, 1, 1),
            updated_at=datetime(2026, 1, 1),
        )
        payload = _mocap_job_payload(job)
        self.assertEqual(payload["dataset_ids"], [])
        self.assertEqual(payload["description"], "")


if __name__ == "__main__":
    unittest.main()
