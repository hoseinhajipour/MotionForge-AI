import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import URLError
from unittest.mock import patch

from backend.services import mixamo_hub


class MixamoHubTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.cache = Path(self.temporary_directory.name)
        self.prompts = {
            "Walking.fbx": {"description": "Walking forward"},
            "Running.fbx": {"description": "Running forward"},
        }
        self.frames = {"Walking.fbx": 48, "Running.fbx": 72}
        (self.cache / "animation_motion_prompts.json").write_text(
            json.dumps(self.prompts),
            encoding="utf-8",
        )
        (self.cache / "animation_motion_frames.json").write_text(
            json.dumps(self.frames),
            encoding="utf-8",
        )
        self.cache_patcher = patch.object(mixamo_hub, "MIXAMO_DATA_DIR", self.cache)
        self.cache_patcher.start()

    def tearDown(self):
        self.cache_patcher.stop()
        self.temporary_directory.cleanup()

    def test_catalog_filters_clips_and_reports_local_cache_state(self):
        cached_clip = self.cache / "animation_motion" / "Walking.fbx"
        cached_clip.parent.mkdir()
        cached_clip.write_bytes(b"fbx")

        result = mixamo_hub.list_mixamo_clips("walk", 30)

        self.assertEqual(result["total_count"], 2)
        self.assertEqual(
            result["clips"],
            [{
                "filename": "Walking.fbx",
                "label": "Walking forward",
                "frames": 48,
                "downloaded": True,
            }],
        )

    def test_download_caches_only_requested_catalog_clip(self):
        with patch.object(mixamo_hub, "_request_bytes", return_value=b"fbx") as request:
            path, label = mixamo_hub.download_mixamo_clip("Running.fbx")

        self.assertEqual(path.read_bytes(), b"fbx")
        self.assertEqual(label, "Running forward")
        self.assertEqual(request.call_count, 1)
        self.assertIn("/animation_motion/Running.fbx", request.call_args.args[0])

    def test_download_rejects_clip_not_in_catalog(self):
        with patch.object(mixamo_hub, "_request_bytes") as request:
            with self.assertRaises(mixamo_hub.MixamoDatasetError):
                mixamo_hub.download_mixamo_clip("../outside.fbx")

        request.assert_not_called()

    def test_request_uses_curl_fallback_after_python_tls_failure(self):
        response = type("CurlResult", (), {"returncode": 0, "stdout": b"metadata", "stderr": b""})()
        with patch.object(mixamo_hub, "urlopen", side_effect=URLError("TLS unavailable")):
            with patch.object(mixamo_hub.subprocess, "run", return_value=response) as curl:
                content = mixamo_hub._request_bytes("https://huggingface.co/example.json", 1024)

        self.assertEqual(content, b"metadata")
        self.assertEqual(curl.call_count, 1)


if __name__ == "__main__":
    unittest.main()
