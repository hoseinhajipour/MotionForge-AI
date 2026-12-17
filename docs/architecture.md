# MotionForge AI Architecture

MotionForge AI separates character ingestion, canonical motion planning, rendering, and export.

- `backend/api`: FastAPI route definitions and request schemas.
- `backend/core`: configuration and shared utilities.
- `backend/services`: character analysis, Blender-based FBX extraction, and local motion-model services.
- `backend/database`: SQLite persistence.
- `backend/schemas`: Pydantic API contracts.
- `rigging`: canonical humanoid skeleton and mapping data.
- `animation`: canonical motion data and procedural generation.
- `blender`: headless export scripts.
- `storage/motion_datasets`: user-supplied FBX clips and canonicalized motion samples.
- `storage/local_model`: locally trained personal model weights.

FBX motion is extracted locally through Blender and mapped to the canonical humanoid joints. A compact NumPy MLP is trained on labeled frame sequences and saved locally. Prompt-to-label matching selects a learned clip; the model interpolates its pose over the requested duration. If no trained match exists, the local motion library is tried, then the existing procedural provider. No external model service is called.
