"""Generate and verify a short local Gen 3 motion example."""
import numpy as np
from tools.audit_model import records, LOCAL_MODEL_PATH
from backend.services.local_motion_model import generate_local_motion
from backend.api.routes import local_training_status

def main():
    data = records()
    status = local_training_status()
    assert status["gen3"]["ready"], status
    prompt = "walk for 2 seconds then wave for 3 seconds"
    motion, provider = generate_local_motion(prompt, data, 5, 30, True, True,
        gen3_path=LOCAL_MODEL_PATH.with_name("gen3.npz"))
    assert provider == "gen3"
    arrays = {k:v for k,v in motion.items() if isinstance(v,np.ndarray)}
    for key in ("root_translation","body_rotations","contact_probability"):
        assert len(arrays[key]) == 150 and np.isfinite(arrays[key]).all()
    assert np.ptp(arrays["body_rotations"],axis=0).max() > .1
    output = LOCAL_MODEL_PATH.parent.parent / "Gen3-Walk-Wave.npz"
    np.savez_compressed(output,**arrays,provider=provider,prompt=prompt,fps=30)
    print(status,output,motion["timeline"].get("actions"))

if __name__ == "__main__":
    main()
