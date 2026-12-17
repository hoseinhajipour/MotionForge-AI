# MotionForge Local 1.0

Portable CPU inference for the MotionForge 55-joint skeleton. The SDK needs Python 3.10+ and NumPy. It has no database, UI, web, Blender or GPU dependency. The wheel contains code only. Keep the weights and optional clip bank next to your script.

## Run locally

```powershell
python -m pip install ./motionforge_local-1.1.0-py3-none-any.whl
python demo.py "walk then run then jump" --mode library
python demo.py "walk forward" --mode neural --output neural.npz
```

```python
from motionforge import MotionModel
import numpy as np
model = MotionModel("motion_model.npz", library="clips.zip")
motion = model.generate("راه برو سپس بپر", duration=5, fps=30, mode="library")
print(motion["source"], motion["label"], motion["rotations_xyz"].shape)
np.savez_compressed("example-motion.npz", **motion)
```

- **neural** uses only the checkpoint. Omit the library argument for a small deployment. Reuse the model instance across requests. The installed v1 network uses a limited English hashed vocabulary. Novel phrases can produce unrelated motion.
- **library** uses the optional local bank and fails on missing matches. The bank includes original joint tracks and labels. It contains no meshes or source paths. Use clips only where you have permission. This package grants no rights to redistribute datasets, weights or outputs.
- **auto** searches the bank first and falls back to neural synthesis for unmatched single actions. Read the returned source and label before accepting results.
- In library mode use short actions separated by “then” or “سپس” for up to eight segments with equal playback times and a short crossfade. Sequences can extend the requested duration to fit each action. Timed pauses are specific to the sit-and-drink composition. Sequence transitions do not solve balance, hand-object contact, heading or interactions with other people. No chair or props are generated.
- Input duration is in seconds up to 60, fps is an integer from 1 to 120. Pass root_motion=False to zero horizontal displacement. Actual duration is len(rotations_xyz)/fps.
- Output is a versioned MotionForge convention. Rotation channels are float32 [frames,55,3] local intrinsic XYZ in radians relative to bind rotation. Apply bindQuaternion * deltaQuaternion. Root channels are float32 [frames,3] in metres, Y up. Add these offsets once at the hips in world coordinates. Use canonical_joints for names. The editor uses six slots with XYZ in the first three. These are not 6D rotation vectors. Retargeting, rig-dependent constraints, facial animation and contacts stay in the host app.

## ONNX

The ONNX network consumes numeric features. For Python use the matching encoder from the wheel.

```python
import onnxruntime as ort
from motionforge import features
session = ort.InferenceSession("motion.onnx", providers=["CPUExecutionProvider"])
rotations, root = session.run(None, {"features": features("walk", 120, 1)})
```

The example above is for the included v1 checkpoint. A v2 export requires tokenizer version 2. See manifest.json for the version. For non-Python hosts, example.npz provides reference input and outputs. The embedded graph includes denormalization, metre conversion and clipping. Do not convert centimetres again. An ONNX runtime must support opset 17. The optional clip bank and text encoder are outside the graph.

## Evaluation and scope

See model-audit.json for training reconstruction errors on 64 normalized time samples per clip. The angular metric averages geodesic distance between joint rotations over 22 main joints. The root metric averages Euclidean distance in metres. The audit uses the exact training labels, including repeated labels. It measures neither accuracy on unseen text nor motion realism. The model learned a single continuous trajectory per prompt using text hashes and a phase grid. The bank improves access to recorded motions and does not change model weights. Existing training data may contain duplicates or biased coverage. No benchmark of the fraction of all possible human activities is available.


