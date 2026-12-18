# Rig Manager
Choose a saved body animation and open Rig Manager in the right panel. Preview & export on selects the destination character. Animation history, pose edits and generation remain attached to the source project. Reset the target to return to the source.

Auto detect uses humanoid aliases, unique assignments and direct parent chains. Search for a joint and change its selection to override it. Assigning a used bone transfers the assignment. Unassigned explicitly skips it. Save profile stores these overrides, rest alignment and stride scale in local browser storage per character and origin. Revert restores the saved settings. Export uses the active preview settings even before saving.

The runtime assumes a Y-up humanoid after GLB import. The 55 channels use the ch01 reference in frontend/src/bind.json. Hips carry displacement. Body heading uses the thigh span, and displacement uses the ratio of leg lengths. Arm calibration aligns shoulders to elbows and elbows to wrists before converting local quaternion deltas. Root and separate shoulder slots can be absent. Corrective, control and face rigs are not solved. Back-end contact and interaction constraints are still source-rig specific. Use GLB with skin and deform bones. Unity Avatar assets, Unreal assets and Blender control rigs must first be exported. A humanoid convention cannot identify the original authoring tool with certainty.

Local QA uses the running editor on port 5173 and API on 18010. From frontend, run node test-rig-ui.mjs and node test-rig-export.mjs with the included local projects. Run node rig-lab.mjs export to bake the synthetic UE5 test and node rig-lab.mjs 1 to create review frames. Synthetic fixtures derive from ch01 with renamed bones, changed arm rest angles and rotated local axes. They do not certify native engine imports.

## IK and body proportions

Playback and baked exports share a two-bone solver. The animated pose guides knee and elbow bends. Arm reach adapts to target limb length. Pin a wrist to a scene position over a frame range and adjust its weight. Unreachable goals stop at the available reach.

Foot locking uses ankle and toe heights on a flat floor. During stance it anchors the ankle with limited hip correction. In-place gait retains horizontal motion. Zero lock strength bypasses this step. Named twist helpers distribute axial rotation along the arms and legs.

Run node test-ik.mjs from frontend to check pins, reach limits and synthetic twist helpers.

## Automatic body rig

Import character in the editor fits a 59-joint skeleton (22 body, 30 finger and 7 facial joints) and up to four weights per vertex before upload. Existing skins pass through unchanged. The source file stays intact. The direct API expects an already rigged file. Choose the imported model as a Rig Manager target or generate a body clip for it.

Use a single upright Y-up humanoid facing +Z with separated legs and extended arms, preferably a T pose. Open A poses are approximate. Use embedded, uncompressed float mesh positions. The fit assumes a symmetric silhouette. Long garments, props, folded limbs and extreme shapes can lead to incorrect weights. Phase 5 traces each arm along welded triangle edges, then fits the elbow between the upper and lower arm. It supports lowered arms and flexed elbows when the surface is continuous from shoulder to fingers and separate from the torso below the armpit. Disconnected limbs fall back to the shared arm slope. Fused limbs, folded hands and extreme asymmetry remain unreliable. Each hand uses five estimated finger lanes in a local palm frame. Paired detached eye features refine the estimated face landmarks. The fit cannot separate fused fingers or create eyelids on a mesh without them. Facial joints approximate jaw, mouth corners, brows and upper lids. Thin separate eye-level meshes are kept rigid. Triangle-edge smoothing blends neighboring weights before retaining the strongest four influences. Import the original unskinned mesh to refit a phase 3 character.

Run node phase4.mjs 1 for the comparison with the saved phase 3 AutoRig-1.glb and AutoRig-2.glb in storage. Fixtures 1 and 2 use the original T pose. Fixtures 3 and 4 tilt their arms before fitting. Run node test-phase4.mjs to bake motion with explicit finger and facial test channels for all four GLBs.

Run node auto-review.mjs 1 in frontend with the editor running and four0.json and four1.json in storage/run. The review strips the ch01 skin and also tests char02-no-rig. It reloads each GLB, checks weights and IK chains, then renders frames.

## Phase 5 review

Run node phase5.mjs 1 in frontend with the editor running and four1.json in storage/run. The review uses Ghazanfar.glb and shervin.glb in characters, constructing unskinned lowered and bent meshes in memory. The frozen v4 fixture is only used for comparison. The first two comparisons show the original input where the previous solver rejected it. The closeups use the original T meshes with controlled finger and face channels. Errors in storage/run/phase5.json are left elbow, left wrist, right elbow, right wrist distances in model units. The elbow hinge and nominal wrist positions come from the fixture, not artist annotations.
