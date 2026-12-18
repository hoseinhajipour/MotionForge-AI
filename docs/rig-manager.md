# Rig Manager
Choose a saved body animation and open Rig Manager in the right panel. Preview & export on selects the destination character. Animation history, pose edits and generation remain attached to the source project. Reset the target to return to the source.

Auto detect uses humanoid aliases, unique assignments and direct parent chains. Search for a joint and change its selection to override it. Assigning a used bone transfers the assignment. Unassigned explicitly skips it. Save profile stores these overrides, rest alignment and stride scale in local browser storage per character and origin. Revert restores the saved settings. Export uses the active preview settings even before saving.

The runtime assumes a Y-up humanoid after GLB import. The 55 channels use the ch01 reference in frontend/src/bind.json. Hips carry displacement. Body heading uses the thigh span, and displacement uses the ratio of leg lengths. Arm calibration aligns shoulders to elbows and elbows to wrists before converting local quaternion deltas. Root and separate shoulder slots can be absent. Corrective, control and face rigs are not solved. Back-end contact and interaction constraints are still source-rig specific. Use GLB with skin and deform bones. Unity Avatar assets, Unreal assets and Blender control rigs must first be exported. A humanoid convention cannot identify the original authoring tool with certainty.

Local QA uses the running editor on port 5173 and API on 18010. From frontend, run node test-rig-ui.mjs and node test-rig-export.mjs with the included local projects. Run node rig-lab.mjs export to bake the synthetic UE5 test and node rig-lab.mjs 1 to create review frames. Synthetic fixtures derive from ch01 with renamed bones, changed arm rest angles and rotated local axes. They do not certify native engine imports.

## IK and body proportions

Playback and baked exports share a two-bone solver. The animated pose guides knee and elbow bends. Arm reach adapts to target limb length. Pin a wrist to a scene position over a frame range and adjust its weight. Unreachable goals stop at the available reach.

Foot locking uses ankle and toe heights on a flat floor. During stance it anchors the ankle with limited hip correction. In-place gait retains horizontal motion. Zero lock strength bypasses this step. Named twist helpers distribute axial rotation along the arms and legs.

Run node test-ik.mjs from frontend to check pins, reach limits and synthetic twist helpers.
