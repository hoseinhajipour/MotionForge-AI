# MotionForge AI Implementation Plan

## Phase 1: Functional Foundation

1. Set up a FastAPI backend and SQLite-backed project structure.
2. Implement character upload and GLB/glTF analysis from embedded GLTF JSON.
3. Implement a canonical 55-joint humanoid skeleton and deterministic procedural prompt planner.
4. Generate canonical NPZ body and facial animation data.
5. Provide REST endpoints for import, analysis, generation, and export.
6. Build a React, TypeScript, Vite, and Three.js animation studio.
7. Preview uploaded characters with orbit controls and generated animations.
8. Export NPZ metadata and animated GLB; emit an editable Blender Python export script.
9. Add tests for planning, motion shape, loop continuity, and export status.

## Known Initial Limitations

- Blender is not installed in the current environment, so `.blend` export is prepared but unavailable until Blender is configured.
- Procedural generation is real and deterministic, not an untrained neural model.
- UniRig, UniMate, retraining, and external checkpoints are not installed.
- FBX and `.blend` import require Blender or a future provider.
