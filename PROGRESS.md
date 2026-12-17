# Progress

## 2026-12-14

- Environment inspected: Windows 11, Python 3.11 available, NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM.
- Blender executable not found.
- Phase 1 implementation started.
- Backend and frontend dependencies installed.
- FastAPI character, animation, export, and health endpoints implemented.
- Procedural canonical 55-joint/52-channel motion engine implemented.
- React/Three.js animation studio implemented.
- Backend tests pass: 3/3.
- Frontend production build passes.
- Blender executable unavailable; Blender export remains pending local installation.
- GLB preview now loads through a dedicated `model/gltf-binary` route; legacy specular-glossiness diffuse maps are converted to standard PBR for preview, and linked image assets can be included during import.
- Facial animation is disabled with a Persian warning when neither facial blend shapes nor facial bones are detected; body animation remains available.
- Regression tests pass: 7/7; frontend production build passes.
- Generate Animation now validates the prompt, shows pending/success/error feedback, and sends editable standard and advanced settings to the API.
- Browser verification: a custom 2-second/24-FPS request generated 48 frames and persisted emotion, style, root motion, loop, and seed settings; default 4-second/30-FPS request generated 120 frames.
- Model and project management now supports editable names, generated thumbnails, deletion, and persistent per-project animation history with reload.
- Existing project/history data is migrated once; deleting a project remains effective across backend restarts.
- Browser verification: thumbnails display, project histories list saved animations, and a saved 24-frame animation reloads into the viewport. Backend compilation and the frontend production build pass.
- Added a private local FBX motion dataset flow with labels, clip management, Blender-based canonical extraction, and local NumPy MLP training. Matching actions use source-clip retargeting; unmatched actions use procedural generation.
- Local model training and motion-selection tests pass; the generated FBX extraction script compiles. At initial implementation, real FBX import was unverified because Blender was not detected.
- Added an on-demand Mixamo catalog browser with selected-clip caching and Blender-backed import into the local training dataset; the full dataset is not downloaded automatically.
- Added a Windows curl fallback after Python's TLS request failed; verified the live pinned catalog lists 2,317 clips. Backend tests pass: 9/9; frontend build passes.
- Fixed Blender discovery to include versioned Windows installs; detected and launched the existing Blender 5.1 installation.
- Initially imported 10 selected Mixamo FBX clips and trained the local model; later expanded the canonical training dataset to the entire moving library.
- Downloaded and verified all 2,317 `animation_motion` FBX files into the local Mixamo cache (1.276 GiB); no Y-Bot/render variants or partial files.
- Blender 5.1 imported all 2,317 clips, and the local NumPy model finished training. For a prompt that matches a library action, generation now retargets the source clip directly rather than using the smoothed neural regression; unmatched prompts use procedural generation.
- Fixed GLB motion application: Mixamo bone prefixes and finger-joint suffixes now map to canonical joints; animation deltas compose with each GLB bone's rest quaternion instead of replacing its bind pose. Motion matching now prioritizes action verbs, preventing "stomps twice" from matching an unrelated "Spank Twice" clip.
- Browser verification on `ch01.glb`: Generate returned 120 frames, selected `Stomp.fbx` for the stomp prompt, and applied motion to 53/55 canonical joints. The stomp motion now preserves the source clip's frame data; backend tests pass.
- Diagnosed the floating appearance on `ch01.glb`: a non-skinned `Icosphere` extends to Y=-1, while the actual skinned character starts near Y=0.004. The viewport grid was incorrectly aligned to the Icosphere; it now derives its height from skinned-character bounds.
- Corrected Mixamo torso mapping to Spine1/Spine2 and prevented two canonical channels from overwriting the same shoulder bone. Hip/root translations now use meters, preserve vertical hip motion with root motion disabled, and apply through the mapped hips bone. Added a 0.5x–2.5x speed setting (2x default) that also sets saved/exported playback FPS.
