import os
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.services import export_service


class FbxInputTests(unittest.TestCase):
    def test_invalid_or_external_resources_rejected_before_blender(self):
        for doc in [{}, {"animations":[{}], "meshes":[{}], "images":[{"uri":"external.png"}]},
                    {"animations":[{}], "meshes":[{}], "buffers":[{"uri":"external.bin"}]}]:
            payload = json.dumps(doc).encode()
            header = struct.pack("<4sIIII", b"glTF", 2, 20+len(payload), len(payload), 0x4E4F534A)
            with self.assertRaises(ValueError):
                export_service.convert_animated_glb("unused",io.BytesIO(header+payload),30,120)


class BlenderDiscoveryTests(unittest.TestCase):
    def test_discovers_latest_versioned_windows_install(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            program_files = Path(temporary_directory)
            for version in ("4.3", "5.1"):
                install = program_files / "Blender Foundation" / f"Blender {version}"
                install.mkdir(parents=True)
                (install / "blender.exe").touch()

            with patch.object(export_service, "BLENDER_EXECUTABLE", ""):
                with patch.dict(os.environ, {"ProgramFiles": str(program_files), "LOCALAPPDATA": str(program_files)}):
                    executable = export_service.find_blender()

        self.assertEqual(
            executable,
            str(program_files / "Blender Foundation" / "Blender 5.1" / "blender.exe"),
        )


if __name__ == "__main__":
    unittest.main()
