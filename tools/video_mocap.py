"""Background worker that captures motion from an uploaded video.

Spawned as a separate process by the API so the pose model's GPU context (and
any native crash) stays isolated from the web server. Progress and the
resulting motion-library rows are written straight to the local database.
"""
import argparse
import json
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

from backend.core.config import DATA_DIR, MOCAP_DIR
from backend.database.db import (
    MotionCaptureJobRecord,
    MotionDatasetRecord,
    SessionLocal,
)
from backend.services.video_mocap import extract_motion


def _video_path(job_id: str, filename: str) -> Path:
    suffix = Path(filename).suffix or ".mp4"
    return MOCAP_DIR / job_id / f"source{suffix}"


def _update(job_id: str, **fields) -> None:
    with SessionLocal() as db:
        job = db.get(MotionCaptureJobRecord, job_id)
        if not job:
            return
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = datetime.utcnow()
        db.commit()


def run(job_id: str) -> None:
    with SessionLocal() as db:
        job = db.get(MotionCaptureJobRecord, job_id)
        if not job:
            raise SystemExit(f"Unknown motion capture job {job_id}")
        label = job.label
        description = job.description
        fps = float(job.source_fps or 30.0)
        filename = job.filename

    video = _video_path(job_id, filename)
    if not video.is_file():
        _update(job_id, status="failed", message="The uploaded video is missing.")
        raise SystemExit(1)

    _update(job_id, status="running", progress=0.02, message="Loading pose model")
    throttle = {"time": 0.0}

    def progress(fraction: float, message: str) -> None:
        now = time.time()
        if fraction >= 1.0 or now - throttle["time"] > 0.5:
            throttle["time"] = now
            _update(job_id, progress=float(fraction), message=message)

    try:
        dataset_dir = DATA_DIR / "motion_datasets" / job_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dataset_id = str(uuid.uuid4())
        motion_path = dataset_dir / f"{dataset_id}.npz"
        info = extract_motion(video, motion_path, target_fps=fps, progress=progress)
        with SessionLocal() as db:
            db.add(
                MotionDatasetRecord(
                    id=dataset_id,
                    source_name=filename,
                    label=label,
                    description=description,
                    file_path=str(video),
                    motion_path=str(motion_path),
                    frame_count=int(info["frame_count"]),
                    source_fps=float(info["fps"]),
                )
            )
            db.commit()
        _update(
            job_id,
            status="done",
            progress=1.0,
            message=f"Captured {info['frame_count']} frames with the {info['device']} pose model.",
            dataset_ids=json.dumps([dataset_id]),
            frame_count=int(info["frame_count"]),
            device=str(info["device"]),
        )
        print(f"100.0% Motion captured ({info['device']})", flush=True)
    except Exception as error:  # noqa: BLE001 - report any failure to the UI
        traceback.print_exc()
        _update(job_id, status="failed", progress=0.0, message=str(error))
        print(f"0.0% {error}", flush=True)
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture motion from a video")
    parser.add_argument("--job", required=True, help="Motion capture job id")
    arguments = parser.parse_args()
    run(arguments.job)


if __name__ == "__main__":
    main()
