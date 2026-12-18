# MotionForge Gen 3

Run scripts/start_local.ps1. The launcher prefers the CUDA environment in $HOME/.venvs/motionforge3. This build used Python 3.14 and PyTorch 2.15.0+cu132 with requirements.txt. Use the same environment for the commands below.

- python -m tools.train_gen3 trains and saves storage/local_model/gen3.npz.
- python -m tools.sample_gen3 checks the saved model and writes storage/Gen3-Walk-Wave.npz.
- python -m tools.audit_gen3 evaluates the stored weights and writes docs/gen3-audit.json.

Select Gen 3 in the editor or send the existing API field `"gen2": "gen3"`. Use the library for exact clip playback. The network uses five residual blocks with depthwise temporal filters and stores half-precision weights. Training and inference select CUDA when available and otherwise use CPU. Weight size excludes PyTorch and the required motion library. Unmatched prompts may fail. Contact targets are approximate.

The evaluation measures restoration of matching references with synthetic noise. See gen25-audit.json for the historical baseline. Gen 3 reduces noisy rotation error and acceleration but changes clean poses more. The old standalone ONNX packages are retired.
## Upper-body adaptation

The studio checkpoint contains a 6,782-parameter pose head trained on the frozen Gen 3 encoder and local rig features. It runs after contact constraints for supported walking, waving and standing jump labels on compatible Mixamo rigs. The studio masks the active waving arm and both jumping arms. Other labels bypass the head. The direct low-level refine() function has no rig input and only runs the original denoiser.

Training uses the ch01 rig as the reference. The full trainer runs tools.fit_gen3_pose.fit when this rig and the relevant clips are available. Running python -m tools.fit_gen3_pose alone writes a candidate checkpoint. Evaluate it before promotion. The teacher is backend/services/gen3_pose.py. The renderer applies no corrections.

The frozen encoder was previously fitted to the local library. For the head, 9 unique clips provided training data with temporal resampling and pose augmentation. Another 5 clips (262 frames) were used for development evaluation, including choosing features. These are not an independent test set. The mean relative rotation angle across 10 upper-body joints measures agreement with the rig solver. It does not measure perceived realism. The report in gen3-pose-metrics.json separates raw neural predictions from deployed predictions after smoothing and arm masking.
