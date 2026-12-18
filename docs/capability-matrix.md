# Capability Matrix

| Capability | Status | Notes |
|---|---|---|
| GLB character import | Implemented | Embedded GLTF JSON analysis; external image files may be selected alongside the GLB |
| Model/project management | Implemented | Editable names, generated model thumbnails, and model/project deletion |
| Project animation history | Implemented | Animations are saved per project and can be loaded again |
| Procedural body motion | Implemented | Deterministic prompt-based motion |
| Procedural facial motion | Implemented | 52-channel representation; gated when no facial morphs or face bones are detected |
| Local FBX motion dataset | Implemented | Single-file and folder imports; Blender canonicalizes common Mixamo, Unity Humanoid, and Unreal Mannequin/Manny rigs and reports core-bone coverage |
| Personal Gen 3 training | Implemented | Local training from the canonical motion dataset |
| Gen 5 motion-library adapter | Implemented | GPU-first phase-conditioned training over usable labeled clips; inference accepts close label matches and rejects unsupported action prompts |
| Mixamo body retargeting | Implemented | Mixamo torso chain mapping, one-to-one bone assignment, metric hip translation, and configurable playback speed |
| 3D browser preview | Implemented | Three.js GLTFLoader; dedicated GLB MIME endpoint, PBR conversion for legacy specular-glossiness materials, companion texture serving, and a floor grid aligned to skinned-character bounds |
| NPZ motion export | Implemented | Canonical compressed format |
| Animated GLB export | Partial | Preserves character GLB and bundles canonical NPZ/metadata; native channel baking pending |
| Blender export | Available locally | Blender 5.1 executable is detected; actual export remains unverified |
| FBX/BLEND import | Available locally | Blender 5.1 FBX motion extraction verified across the moving Mixamo library |
| UniMate/UniRig | Not integrated | External checkpoints/licenses require approval |
