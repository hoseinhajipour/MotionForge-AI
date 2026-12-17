import unittest

import numpy as np

from animation.motion_path import apply_motion_path

JOINTS = 55


def _body(frames):
    return np.zeros((frames, JOINTS, 6), np.float32)


def _root(frames):
    return np.zeros((frames, 3), np.float32)


class ApplyMotionPathTests(unittest.TestCase):
    def test_straight_path_projects_root(self):
        body, root = _body(60), _root(60)
        self.assertTrue(apply_motion_path(body, root, [[0.0, 0.0], [10.0, 0.0]]))
        self.assertAlmostEqual(float(root[0, 0]), 0.0, places=3)
        self.assertAlmostEqual(float(root[-1, 0]), 10.0, places=3)
        self.assertLess(float(np.max(np.abs(root[:, 2]))), 1e-4)
        self.assertTrue(np.all(np.diff(root[:, 0]) > 0))

    def test_degenerate_path_is_rejected(self):
        body, root = _body(10), _root(10)
        self.assertFalse(apply_motion_path(body, root, [[1.0, 1.0]]))

    def test_tangent_faces_path_direction(self):
        body, root = _body(30), _root(30)
        # Path runs along +z, so a stationary source yields a zero yaw.
        apply_motion_path(body, root, [[0.0, 0.0], [0.0, 10.0]])
        self.assertLess(float(np.max(np.abs(body[:, 0, 1]))), 0.05)
        self.assertLess(float(np.max(np.abs(body[:, 1, 1]))), 0.05)

    def test_path_heading_uses_hips_without_overwriting_root_joint(self):
        body, root = _body(30), _root(30)
        body[:, 0, 1] = .37
        points = [[0.0, 0.0], [5.0, 0.0]]
        self.assertTrue(apply_motion_path(body, root, points))
        np.testing.assert_allclose(body[:, 0, 1], .37, atol=1e-6)
        self.assertTrue(np.all(np.abs(body[:, 1, 1]) > .1))

    def test_curved_path_stays_smooth(self):
        body, root = _body(60), _root(60)
        apply_motion_path(body, root, [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]])
        self.assertTrue(np.all(np.isfinite(root)))
        yaw = np.unwrap(body[:, 0, 1].astype(np.float64))
        self.assertLess(float(np.max(np.abs(np.diff(yaw)))), 0.6)

    def test_flip_rotates_half_turn(self):
        plain_body, plain_root = _body(30), _root(30)
        flip_body, flip_root = _body(30), _root(30)
        points = [[0.0, 0.0], [0.0, 10.0]]
        apply_motion_path(plain_body, plain_root, points)
        apply_motion_path(flip_body, flip_root, points, flip=True)
        delta = np.abs((flip_body[:, 1, 1] - plain_body[:, 1, 1] + np.pi) % (2 * np.pi) - np.pi)
        self.assertGreater(float(np.min(delta)), 3.0)

    def test_duplicate_waypoints_are_removed_safely(self):
        body, root = _body(45), _root(45)
        self.assertTrue(apply_motion_path(
            body, root, [[0, 0], [0, 0], [4, 0], [4, 4], [4, 4]]))
        self.assertTrue(np.isfinite(body).all())
        self.assertTrue(np.isfinite(root).all())
        self.assertGreater(float(root[-1, 0] + root[-1, 2]), 7.5)

    def test_sharp_turn_has_bounded_yaw_velocity(self):
        body, root = _body(90), _root(90)
        self.assertTrue(apply_motion_path(
            body, root, [[0, 0], [5, 0], [5, 0.1]], fps=30, smooth_seconds=0))
        yaw = np.unwrap(body[:, 0, 1].astype(np.float64))
        self.assertLessEqual(float(np.max(np.abs(np.diff(yaw)))), np.deg2rad(12.1))

    def test_non_finite_path_is_rejected_without_mutation(self):
        body, root = _body(10), _root(10)
        before_body, before_root = body.copy(), root.copy()
        self.assertFalse(apply_motion_path(body, root, [[0, 0], [np.nan, 1]]))
        np.testing.assert_array_equal(body, before_body)
        np.testing.assert_array_equal(root, before_root)


if __name__ == "__main__":
    unittest.main()
