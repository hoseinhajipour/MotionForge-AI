from pathlib import Path
import argparse
import numpy as np
from motionforge import MotionModel

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--mode", choices=["auto","neural","library"], default="auto")
    parser.add_argument("--duration", type=float, default=4)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--output", default="motion-output.npz")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    bank = folder / "clips.zip"
    model = MotionModel(folder/"motion_model.npz", bank if bank.exists() and args.mode != "neural" else None)
    motion = model.generate(args.prompt, args.duration, args.fps, mode=args.mode)
    with open(args.output, "xb") as file:
        np.savez_compressed(file, **motion)
    print(motion["source"], ascii(motion["label"]), motion["rotations_xyz"].shape, args.output)

