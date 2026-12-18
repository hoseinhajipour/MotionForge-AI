from pathlib import Path
import os


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("MOTIONFORGE_DATA_DIR", ROOT / "storage")).resolve()
DB_URL = os.getenv("MOTIONFORGE_DB_URL", f"sqlite:///{(DATA_DIR / 'motionforge.db').as_posix()}")
BLENDER_EXECUTABLE = os.getenv("BLENDER_EXECUTABLE", "")
MIXAMO_DATA_DIR = Path(
    os.getenv(
        "MOTIONFORGE_MIXAMO_DIR",
        str(Path(os.getenv("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "MotionForge AI" / "mixamo"),
    )
).resolve()
MOCAP_DIR = DATA_DIR / "mocap"
POSE_LANDMARKER_MODEL = Path(
    os.getenv(
        "MOTIONFORGE_POSE_MODEL",
        str(DATA_DIR / "models" / "pose_landmarker_full.task"),
    )
).resolve()
FACE_LANDMARKER_MODEL = Path(
    os.getenv(
        "MOTIONFORGE_FACE_MODEL",
        str(DATA_DIR / "models" / "face_landmarker.task"),
    )
).resolve()
MAX_MOCAP_VIDEO_BYTES = int(os.getenv("MOTIONFORGE_MAX_MOCAP_BYTES", str(500 * 1024 * 1024)))

DATA_DIR.mkdir(parents=True, exist_ok=True)
MOCAP_DIR.mkdir(parents=True, exist_ok=True)
