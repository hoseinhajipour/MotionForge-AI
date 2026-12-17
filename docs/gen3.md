# MotionForge Gen 3

Run scripts/start_local.ps1. The launcher prefers the CUDA environment in $HOME/.venvs/motionforge3. This build used Python 3.14 and PyTorch 2.15.0+cu132 with requirements.txt. Use the same environment for the commands below.

- python -m tools.train_gen3 trains and saves storage/local_model/gen3.npz.
- python -m tools.sample_gen3 checks the saved model and writes storage/Gen3-Walk-Wave.npz.
- python -m tools.audit_gen3 evaluates the stored weights and writes docs/gen3-audit.json.

Select Gen 3 in the editor or send the existing API field `"gen2": "gen3"`. Use the library for exact clip playback. The network uses five residual blocks with depthwise temporal filters and stores half-precision weights. Training and inference select CUDA when available and otherwise use CPU. Weight size excludes PyTorch and the required motion library. Unmatched prompts may fail. Contact targets are approximate.

The evaluation measures restoration of matching references with synthetic noise. See gen25-audit.json for the historical baseline. Gen 3 reduces noisy rotation error and acceleration but changes clean poses more. The old standalone ONNX packages are retired.
