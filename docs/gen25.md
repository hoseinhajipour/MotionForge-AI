# Gen 2.5 in the studio

Select **Motion source → Gen 2.5 · Adaptive**. Training uses the local PyTorch environment (requirements-gen2.txt). The separate checkpoint lives at storage/local_model/gen25.npz. The previous engines remain available. Run python -m tools.train_gen25 or use Train Gen 2.5 after changing the library.

## What is learned

A temporal convolutional network takes 6D rotation rows for the main joints, root velocity and hashed prompt features. It learns residual corrections and two contact probabilities from 48-frame training crops. Contact targets are approximate ankle-height and velocity labels. Inference accepts variable frame counts. Every prediction uses a reference. The studio converts rotations to bind-relative XYZ for existing rigs. The older portable Gen 2 ONNX graph does not implement this model.

## Planning and constraints

The planner matches library labels, ranks duplicate takes by initial pose or smoothness, repeats compatible locomotion and gesture cycles at the captured rate and blends joins on the rotation manifold. Try "walk for 2 seconds then wave for 3 seconds". Explicit durations take priority over playback speed. Unmatched actions can still return 422. Noncyclic actions hold their last pose when extra time remains.

Keep floor constraints enabled for foot IK. The solver uses the loaded Mixamo rig and bounded corrections. In-place playback keeps the horizontal stride. With root movement, the solver tries to stabilize each support interval in world space. Path overrides can still cause sliding. Stored quality metrics use radians and metres with playback seconds. The acceptance check compares neural corrections with the guide before rig constraints.

The fridge and seated TV scenarios use authored scene geometry and rig-specific placement, not a general collision solver. They are supported for compatible rigs in single-prompt generation without a waypoint override. Scene props are included in browser GLB export. Editing saved poses can invalidate contact alignment.

## Evaluation

Run python -m tools.audit_gen25 with both current checkpoints to reproduce docs/gen25-audit.json. This tests matched reference reconstruction with synthetic noise, not text-only synthesis. Each model receives the same reference. The comparison excludes studio filters, rig constraints and scene interaction.
