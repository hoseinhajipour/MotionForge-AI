import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.services.local_motion_model import (
    _best_dataset, _load_training_examples, dataset_signature, generate_local_motion, train_local_model,
)
from rigging.canonical_skeleton import CANONICAL_JOINTS


class LocalMotionModelTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        body = np.zeros((12, len(CANONICAL_JOINTS), 6), dtype=np.float32)
        phases = np.linspace(0.0, 1.0, len(body), dtype=np.float32)
        hips_index = CANONICAL_JOINTS.index("hips")
        body[:, hips_index, 0] = np.sin(phases * np.pi)
        root = np.zeros((len(body), 3), dtype=np.float32)
        root[:, 1] = 0.1 * np.sin(phases * np.pi)
        root[:, 2] = phases
        self.motion_path = self.root / "walk.npz"
        np.savez_compressed(
            self.motion_path,
            body_rotations=body,
            root_translation=root,
            root_translation_units=np.asarray("meters"),
        )
        self.dataset = {
            "id": "walk-clip",
            "label": "walking",
            "motion_path": str(self.motion_path),
            "created_at": "2026-01-01T00:00:00",
        }
        self.model_path = self.root / "model.npz"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_seated_drink_keeps_pause_and_lower_body(self):
        clips = [{**self.dataset, "label": name, "id": name} for name in
                 ("Sitting To Standing", "Standing To Sitting Transition", "Drinking")]
        self.assertEqual(_best_dataset("first stands then sits", clips)[0], clips[1])
        self.assertEqual(_best_dataset("sitting to standing", clips)[0], clips[0])
        motion, provider = generate_local_motion(
            "The person first stands, then sits on a chair, and after 3 seconds, consumes a drink.",
            clips, 10, 30, True, False, speed=2)
        self.assertEqual(provider, "local-sequence")
        timeline = motion["timeline"]
        start, end = timeline["seated"], timeline["drink"]
        self.assertEqual(end-start, 90)
        self.assertEqual(timeline["clips"], [clips[1]["id"], clips[2]["id"]])
        self.assertEqual(np.ptp(motion["body_rotations"][start:end], axis=0).max(), 0)
        self.assertEqual(np.ptp(motion["body_rotations"][start:, 1], axis=0).max(), 0)

    def test_running_repeats_at_source_rate_and_tracks_selected_clip(self):
        body = np.zeros((19,55,6),np.float32)
        body[:,47,0] = np.sin(np.linspace(0,2*np.pi,19))
        root = np.zeros((19,3),np.float32)
        root[:,2] = np.linspace(0,2,19)
        np.savez(self.motion_path,body_rotations=body,root_translation=root,root_translation_units="meters")
        clips = [dict(self.dataset,label="Running"),dict(self.dataset,label="Run Forward",id="stride",source_fps=30)]
        for fps in (30,60):
            step = int(.6*fps)
            a,_ = generate_local_motion("A person running",clips,2,fps,True,True)
            b,_ = generate_local_motion("A person running",clips,4,fps,True,False)
            self.assertEqual(a["source_dataset_id"],"stride")
            np.testing.assert_allclose(a["body_rotations"], b["body_rotations"][:2*fps])
            np.testing.assert_allclose(a["body_rotations"][:step],a["body_rotations"][step:2*step],atol=1e-6)
            self.assertAlmostEqual(a["root_translation"][2*step,2],4)
            self.assertFalse(b["root_translation"][:,2].any())

    def test_direction_speed_and_persian(self):
        clips = [{"label": label} for label in ("Walk Backward", "Slow Walk Forward", "Fast Walk Forward")]
        for prompt in ("سریع به جلو راه برو", "شخصیت سریع به جلو راه می‌رود", "walk forward quickly"):
            self.assertEqual(_best_dataset(prompt, clips)[0], clips[2])
        self.assertIsNone(_best_dataset("turn left", [{"label": "Turn Right"}])[0])

    def test_neural_inference_and_stale_signature(self):
        datasets = [self.dataset]
        train_local_model(datasets, self.model_path, dataset_signature(datasets), epochs=8)
        self.motion_path.unlink()
        def predict():
            return generate_local_motion("walk", datasets, 1, 24, False, False, self.model_path)
        motion, provider = predict()
        self.assertEqual(provider, "local-neural")
        self.assertIsNone(motion["source_dataset_id"])
        self.assertTrue(np.isfinite(motion["body_rotations"]).all())
        self.assertGreater(np.ptp(motion["body_rotations"][:, 1, 0]), 0)
        self.assertTrue(np.all(motion["root_translation"][:, [0, 2]] == 0))
        self.dataset["label"] = "run"
        with self.assertRaisesRegex(ValueError, "Retrain"):
            predict()

    def test_motion_library_selects_matching_local_clip(self):
        result = generate_local_motion(
            prompt="The character walks forward",
            datasets=[self.dataset],
            duration=1.0,
            fps=24,
            hand_animation=True,
            root_motion=True,
        )
        self.assertIsNotNone(result)
        motion, provider = result
        self.assertEqual(provider, "local-library")
        self.assertEqual(motion["body_rotations"].shape, (24, len(CANONICAL_JOINTS), 6))
        self.assertGreater(float(motion["root_translation"][-1, 2]), 0.9)
        self.assertAlmostEqual(float(motion["root_translation"][12, 1]), 0.1, places=2)

    def test_matching_clip_preserves_source_motion_after_training(self):
        train_local_model([self.dataset], self.model_path, "dataset-signature", epochs=80)
        result = generate_local_motion(
            prompt="The character walks forward",
            datasets=[self.dataset],
            duration=1.0,
            fps=24,
            hand_animation=True,
            root_motion=False,
        )
        self.assertIsNotNone(result)
        motion, provider = result
        self.assertEqual(provider, "local-library")
        self.assertEqual(motion["body_rotations"].shape[0], 24)
        self.assertTrue(np.isfinite(motion["body_rotations"]).all())
        self.assertTrue(np.all(motion["root_translation"][:, 0] == 0))
        self.assertTrue(np.all(motion["root_translation"][:, 2] == 0))
        self.assertGreater(float(motion["root_translation"][:, 1].max()), 0.09)
        hips_index = CANONICAL_JOINTS.index("hips")
        source_phases = np.linspace(0.0, 1.0, 12)
        target_phases = np.linspace(0.0, 1.0, 24)
        expected = np.interp(target_phases, source_phases, np.sin(source_phases * np.pi))
        actual = motion["body_rotations"][:, hips_index, 0]
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_unrelated_prompt_does_not_choose_random_training_clip(self):
        result = generate_local_motion(
            prompt="The character smiles",
            datasets=[self.dataset],
            duration=1.0,
            fps=24,
            hand_animation=True,
            root_motion=False,
        )
        self.assertIsNone(result)

    def test_legacy_import_keeps_hip_bob_and_converts_centimeters(self):
        body = np.zeros((4, len(CANONICAL_JOINTS), 6), dtype=np.float32)
        legacy_root = np.zeros((4, 3), dtype=np.float32)
        legacy_root[:, 1] = [0.0, 10.0, 20.0, 0.0]
        legacy_path = self.root / "legacy.npz"
        np.savez_compressed(legacy_path, body_rotations=body, root_translation=legacy_root)
        dataset = {**self.dataset, "motion_path": str(legacy_path)}
        inputs, targets = _load_training_examples([dataset])
        self.assertEqual(inputs.dtype, np.float32)
        self.assertAlmostEqual(float(targets[:, -2].max()), 0.2, places=5)

        result = generate_local_motion(
            prompt="walk forward",
            datasets=[dataset],
            duration=1.0,
            fps=24,
            hand_animation=True,
            root_motion=False,
        )

        self.assertIsNotNone(result)
        motion, _ = result
        self.assertGreater(float(motion["root_translation"][:, 1].max()), 0.19)
        self.assertTrue(np.all(motion["root_translation"][:, [0, 2]] == 0))

    def test_motion_verb_outweighs_incidental_prompt_word_matches(self):
        clips = [
            {"id": "spank", "label": "Spank Twice"},
            {"id": "anger", "label": "Angry Forward Gesture"},
            {"id": "stomp", "label": "Hard Floor Stomp"},
            {"id": "stomping", "label": "Stomping Foot On Ground"},
        ]

        selected, score = _best_dataset(
            "The character becomes extremely angry, clenches both fists and stomps twice",
            clips,
        )

        self.assertIn(selected["id"], {"stomp", "stomping"})
        self.assertGreater(score, 0)

    def test_trained_model_does_not_smooth_matched_source_clip(self):
        train_local_model([self.dataset], self.model_path, "old-signature", epochs=4)
        result = generate_local_motion(
            prompt="walk forward",
            datasets=[self.dataset],
            duration=1.0,
            fps=24,
            hand_animation=True,
            root_motion=False,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result[1], "local-library")


if __name__ == "__main__":
    unittest.main()
