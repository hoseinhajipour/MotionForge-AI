import unittest

import numpy as np

from animation.timeline_compose import compose_timeline, resample

JOINTS = 55
CHANNELS = 6
FACE = 4


def _segment(start, frames, body_value, root_value):
    body = np.full((frames, JOINTS, CHANNELS), body_value, np.float32)
    root = np.zeros((frames, 3), np.float32)
    root[:, 0] = root_value
    face = np.zeros((frames, FACE), np.float32)
    return {"start": start, "body": body, "root": root, "face": face}


class ResampleTests(unittest.TestCase):
    def test_linear_interpolation(self):
        source = np.array([[0.0], [10.0]], np.float32)
        result = resample(source, 3)
        self.assertEqual(result.shape, (3, 1))
        np.testing.assert_allclose(result[:, 0], [0.0, 5.0, 10.0])

    def test_same_length_is_copied(self):
        source = np.arange(12, dtype=np.float32).reshape(4, 3)
        result = resample(source, 4)
        np.testing.assert_allclose(result, source)
        self.assertIsNot(result, source)


class ComposeTimelineTests(unittest.TestCase):
    def test_non_overlapping_segments_are_placed(self):
        pieces = [_segment(0, 10, 1.0, 1.0), _segment(10, 10, 2.0, 2.0)]
        body, root, _ = compose_timeline(pieces, 20, 30)
        self.assertEqual(body.shape, (20, JOINTS, CHANNELS))
        np.testing.assert_allclose(body[5], 1.0)
        self.assertAlmostEqual(float(body[19, 0, 0]), 2.0, places=5)
        # The second window is re-anchored to the first, so the root never jumps.
        np.testing.assert_allclose(root[:, 0], 1.0)

    def test_root_translation_stays_continuous(self):
        first = _segment(0, 10, 0.0, 0.0)
        first["root"][:, 0] = np.linspace(0.0, 1.0, 10)
        second = _segment(10, 10, 0.0, 0.0)
        second["root"][:, 0] = np.linspace(0.0, 1.0, 10)
        _, root, _ = compose_timeline([first, second], 20, 30)
        self.assertLess(float(np.max(np.abs(np.diff(root[:, 0])))), 0.2)
        self.assertAlmostEqual(float(root[-1, 0]), 2.0, places=3)

    def test_gaps_hold_previous_pose(self):
        pieces = [_segment(0, 5, 1.0, 1.0), _segment(10, 5, 2.0, 2.0)]
        body, _, _ = compose_timeline(pieces, 20, 30)
        np.testing.assert_allclose(body[7], 1.0)
        np.testing.assert_allclose(body[17], 2.0)

    def test_overlap_blends_without_jump(self):
        pieces = [_segment(0, 25, 0.0, 0.0), _segment(15, 25, 1.0, 0.0)]
        body, _, _ = compose_timeline(pieces, 40, 30)
        series = body[:, 0, 0]
        self.assertLess(float(np.max(np.abs(np.diff(series)))), 0.2)
        self.assertAlmostEqual(float(series[0]), 0.0, places=5)
        self.assertAlmostEqual(float(series[24]), 1.0, places=3)

    def test_empty_segments_rejected(self):
        with self.assertRaises(ValueError):
            compose_timeline([], 10, 30)


if __name__ == "__main__":
    unittest.main()
