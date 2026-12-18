# MotionForge Gen 5
Install Python, then run these commands in the extracted folder.

    python -m pip install -r requirements.txt
    python generate.py "walk backward while saluting" --seconds 4 --seed 5

The motion.npz result contains 55 local XYZ rotation triples in radians, root translation in metres and the joint order at 30 fps. Use a compatible rig to preview. The standalone runtime only needs the supplied weights, Python, NumPy and SciPy.

Combine one base (stand, walk, walk backward, walk left, walk right, crouch walk, run, jump) with zero or one gesture (wave, salute, cheer, clap, wave with both hands). Slow and fast modify the pace. The seed varies gesture cadence. Use segments in the studio for sequential actions. Unsupported qualifiers can be ignored by the keyword parser.

The model predicts full poses from intent and phase. Training uses 13 source takes to supervise 45 synthetic combinations, sampled at 640 phase pairs each. Three pairs were withheld from optimization and used in visual development. The nearest-clip check compares normalized joint trajectories, not semantic uniqueness or realism. Gen 4 remains available for broader vocabulary.

To reproduce from the repository with CUDA, run python -m tools.train_gen5, python -m tools.evaluate_gen5 and python -m tools.package_gen5.
