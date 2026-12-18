# MotionForge Gen 5
Install Python, then run these commands in the extracted folder.

    python -m pip install -r requirements.txt
    python generate.py "walk backward while saluting" --seconds 4 --seed 5

The motion.npz result contains 55 local XYZ rotation triples in radians, root translation in metres and the joint order at 30 fps. Use a compatible rig to preview. The standalone runtime only needs the supplied weights, Python, NumPy and SciPy.

Combine one base (stand, walk, walk backward, walk left, walk right, crouch walk, run, jump) with zero or one gesture (wave, salute, cheer, clap, wave with both hands). Slow and fast modify the pace. The seed varies gesture cadence. Use segments in the studio for sequential actions. Unsupported qualifiers can be ignored by the keyword parser.

In the MotionForge Studio, an emotion-only prompt such as `angry` uses Gen 5's idle base, then the Studio applies the inferred body, hand and facial expression layers. Combining an action and mood, such as `walk angrily`, keeps the Gen 5 walk base and adds the same emotion layers.

The model predicts full poses from intent and phase. Training uses 13 source takes to supervise 45 synthetic combinations, sampled at 640 phase pairs each. Three pairs were withheld from optimization and used in visual development. The nearest-clip check compares normalized joint trajectories, not semantic uniqueness or realism. Gen 4 remains available for broader vocabulary.

To reproduce from the repository with CUDA, run python -m tools.train_gen5, python -m tools.evaluate_gen5 and python -m tools.package_gen5.

## Extending the motion library

Open **AI training → Add motions → Choose FBX folder** to import a folder in batches. The folder path and FBX names seed motion labels; the preview keeps the relative paths visible. The importer recognizes common Mixamo, Unity Humanoid, and Unreal Mannequin/Manny bone names, reports mapped-joint coverage, and stores each accepted action in the canonical local library. A folder upload is capped at 50 FBX files and 2 GB per request; the Studio sends larger folders in smaller batches.

After import, choose **Train Gen 5 from library**. `tools.train_gen5_library` fits a compact phase-conditioned neural adapter from all usable canonical clips. CUDA is used when available, with CPU fallback. The trainer smooths source trajectories, rejects invalid or high-spike clips, validates held-out frames, and only replaces `gen5_library.npz` after the candidate passes its quality gate. The original compositional Gen 5 checkpoint remains available if an expanded-library training run fails.

The adapter only answers prompts that closely match a learned motion label. Prompts outside its learned labels continue through the existing Gen 5 vocabulary when supported; otherwise generation asks for a matching library motion instead of inventing an unrelated action. Once trained, inference uses the compact `gen5_library.npz` adapter and does not read the original FBX or canonical dataset files. Keep the Gen 5 runtime code and both model checkpoints for standalone use.
