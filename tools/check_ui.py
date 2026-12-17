"""Run studio browser smoke tests against a temporary copy of the local workspace."""
from pathlib import Path
import tempfile, sqlite3, shutil, os, subprocess, sys, time, urllib.request
from contextlib import closing

if __name__ == "__main__":
    second="--gen2" in sys.argv
    training="--training" in sys.argv or second
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        with closing(sqlite3.connect("file:storage/motionforge.db?mode=ro",uri=True)) as src, closing(sqlite3.connect(path/"motionforge.db")) as db:
            src.backup(db)
            if training:
                db.execute("DELETE FROM motion_datasets WHERE id NOT IN (SELECT id FROM motion_datasets ORDER BY created_at LIMIT ?)",(24 if second else 2,))
                db.commit()
        shutil.copytree("storage/local_model",path/"local_model")
        process=subprocess.Popen([sys.executable,"-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","18010","--log-level","warning"],env=dict(os.environ,MOTIONFORGE_DATA_DIR=temp,MOTIONFORGE_DB_URL="sqlite:///"+path.as_posix()+"/motionforge.db"))
        try:
            for i in range(40):
                if process.poll() is not None: raise RuntimeError("Test server exited")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18010/api/training/status",timeout=1):break
                except OSError:time.sleep(.4)
            else:raise RuntimeError("Test API unavailable")
            env=os.environ.copy()
            if second:
                env["GEN2_TRAIN_CHECK"]="1"
            if "--exports" in sys.argv and not training:
                env["MOTIONFORGE_TEST_EXPORTS"]=temp
            subprocess.run(["node","review-training.mjs" if training else "review.mjs"],cwd="frontend",check=True,env=env)
            if "--exports" in sys.argv and not training:
                from backend.services.export_service import find_blender
                subprocess.run([find_blender(),"--background","--factory-startup","--python-exit-code","1",
                                "--python","tools/check_fbx.py","--",temp],check=True)
            if training:
                import numpy as np
                with np.load(path/"local_model"/("gen2.npz" if second else "motion_model.npz")) as net:
                    if second:
                        assert sum(int(net[key]) for key in ("train_count","validation_count","test_count"))==24
                        sys.exit(0)
                    assert int(net["trained_clip_count"]) == 2
        finally:
            process.terminate()
            process.wait()

