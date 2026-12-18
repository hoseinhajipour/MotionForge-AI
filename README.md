# MotionForge AI

Local-first text-to-3D animation foundation for custom humanoid characters.

## Showcase

Create reusable player-controller clips and multi-step cutscenes from prompts. This sample project includes standing idle, walk, run, jump, crouch idle, crouched walk, and death animations, plus a refrigerator interaction and an eight-action cutscene timeline.

![MotionForge editor with an eight-action cutscene timeline](docs/media/cutscene-editor.png)

**Player walk**

![A generated player character walk cycle in the MotionForge editor](docs/media/player-walk.gif)

**Refrigerator interaction**

![A character opening a refrigerator and taking a drink](docs/media/fridge-interaction.gif)

The [full refrigerator editor capture](docs/media/fridge-editor.png) shows the generated prop scene in the editor. These visuals are local editor captures. To reproduce them, start the app and run [tools/capture_showcase.mjs](tools/capture_showcase.mjs) from a workspace with the showcase project populated; see the [Agent Skill guide](.agents/skills/motionforge/SKILL.md) to generate the sample clips.

## Phase 1

- FastAPI character import and analysis
- React/Three.js animation viewport
- Canonical 55-joint motion format
- Deterministic procedural body and facial animation
- Private local motion dataset and trainable neural motion model
- GLB character upload and NPZ motion export
- Blender export script preparation
- SQLite project storage with editable models/projects and per-project animation history

## Run

Quick start (starts any missing local services):

```powershell
.\scripts\start_local.ps1
```

Open the editor at `http://127.0.0.1:5173`; the API reference is at `http://127.0.0.1:8010/docs`. Stop services started by this script with `./scripts/stop_local.ps1`.

Backend:

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\python -m pip install -r requirements.txt
.\\.venv\\Scripts\\python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8010
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

Select the GLB and any external image files it references in the same import. Embedded GLB textures are served with the model; external texture paths are preserved when supplied.

The Animation Studio exposes editable duration, frame rate, emotion, intensity, and style controls. Expand **Advanced settings** to toggle body/face/hands, root motion, looping, and the deterministic seed. Generation errors and progress are shown below the controls.

Imported models receive a generated thumbnail and a default project. Rename or delete models and projects from the sidebar; generated animations are saved to the selected project and can be reloaded from its history.

### Automatic facial setup

Import an unrigged, upright humanoid GLB to open the setup wizard. The scanner checks four horizontal views, anchors detected face landmarks back onto the mesh, adds body, finger, eye, brow, jaw, and lip joints, then bakes 15 core ARKit-named expression targets from those facial controls. Separate mesh parts in the same character follow the generated skeleton. The wizard lets you review mappings and move facial pivots, then preview expressions, gaze, and text-to-viseme lip sync. The first scan downloads the pinned 3.6 MiB MediaPipe Face Landmarker bundle into `storage/models` if it is missing, and verifies its SHA-256 before use. Expression quality depends on the source face topology; a texture-painted mouth cannot gain new interior geometry from vertex deformation alone.

## Personal local motion model

Install Blender locally; the backend detects versioned installs under Program Files and LocalAppData. Set `BLENDER_EXECUTABLE` if Blender is installed elsewhere. In **Local AI Training**, select a motion label, add an FBX animation, and repeat to grow your dataset. Select **Train / update local model** to train the compact NumPy neural model on this machine. No FBX files or training data are sent to a cloud service. By default, matching prompts use the clip library and unmatched prompts use procedural animation. Enable **Advanced settings → Neural generation** (API field `use_neural_model`) to synthesize body movement directly from the trained weights. This experimental model uses hashed words and time features. Start with short prompts close to training labels. Older weights retain their original tokenizer. Retrain for the new Persian aliases and consistent meter units. The API defaults to one OpenBLAS thread unless OPENBLAS_NUM_THREADS is already set.

Training clips and weights stay under `storage/motion_datasets` and `storage/local_model`. Mixamo FBX files are user-provided inputs; make sure your use and storage of them comply with the applicable Mixamo terms.

The Mixamo dataset browser loads its pinned Hugging Face catalog on demand. Downloading caches only the selected FBX under the local application data directory; **Add to training** also imports it into this app's local dataset and requires Blender. The full dataset and rendered/Y-Bot variants are not downloaded automatically. The dataset metadata references Adobe Mixamo terms; those terms do not explicitly clarify AI-training rights, so verify your intended use before importing clips.

## Portable motion model

Read [the SDK guide](docs/portable.md) for standalone CPU inference and ONNX inputs. Release files stay in the local storage directory. To rebuild with the current matching database and checkpoint, use the project environment and install the extra build dependencies from requirements-export.txt.

```powershell
New-Item -ItemType Directory -Force storage/portable
Copy-Item storage/local_model/motion_model.npz storage/portable/
python -m tools.audit_model
python -m tools.build_bank
python -m tools.export_onnx
python -m pip wheel . --no-build-isolation --no-deps -w storage/portable
python -m tools.package_model
python -m tools.verify_package
```

## Studio and training workspace

Open http://127.0.0.1:5173/#/studio for the animation editor or http://127.0.0.1:5173/#/training for dataset management. Selecting the arrow beside a dataset row pins that exact clip in the editor. Editing its prompt unlinks it. Use the Motion source selector to switch between library retrieval and the trained model. Multi-action prompts use the library.

## AI agent skill

The portable Agent Skills package is [.agents/skills/motionforge](.agents/skills/motionforge/SKILL.md). It follows the open `SKILL.md` format and includes the Python helper beside the instructions. Codex and Gemini CLI discover the `.agents/skills` path; Claude Code uses `.claude/skills`. The installer copies the package to the right path for each agent:

```powershell
# Install into a project for Codex, Claude Code, and Gemini CLI
.\scripts\install_skill.ps1 -Agent all -Scope project -Target "C:\Projects\MyGame"

# Or install for all projects on this Windows user account
.\scripts\install_skill.ps1 -Agent all -Scope user
```

After the skill changes are pushed to this GitHub repository, install it into another project with the cross-agent `skills` CLI:

```powershell
npx skills add https://github.com/hoseinhajipour/MotionForge-AI/tree/main/.agents/skills/motionforge `
  --agent codex --agent claude-code --agent gemini-cli --copy -y
```

Use `-Agent codex`, `-Agent claude`, or `-Agent gemini` with the PowerShell installer to install for one agent from this checkout. Start a new agent session after installing. The locations and format follow the [Agent Skills specification](https://agentskills.io/specification), [Codex skill documentation](https://developers.openai.com/api/docs/guides/tools-skills), [Claude Code skill documentation](https://code.claude.com/docs/en/skills), and [Gemini CLI skill documentation](https://geminicli.com/docs/cli/skills/).

The bundled local-first helper imports GLB characters, generates a seven-clip player-controller set, and creates timed prompt sequences through the same API as the editor. From this repository root, use the short wrapper at [tools/motionforge_agent.py](tools/motionforge_agent.py). Check local services and discover characters first:

```powershell
python tools/motionforge_agent.py status
python tools/motionforge_agent.py characters
```

FastAPI exposes the machine-readable contract at `http://127.0.0.1:8010/api/agent/capabilities`. Generated clips are saved to a character project and can be reviewed and exported as animated GLB/FBX from the local editor.

The studio loads the most recent saved animation paused. Space toggles playback, the arrow keys step frames and Escape closes focus mode when the viewport has focus. Save pose edits before exporting. Export GLB bakes rotation, hip movement and available facial channels in the browser. The downloaded file is checked for an animation track before download. This does not change the older server-side export endpoints.

For local integration tests, run the development UI and install Chrome and the frontend dev dependencies. The following commands need a populated local workspace with the original test rig, saved history and clips. They use a temporary SQLite backup and a test API on localhost port 18010. The training check uses two records from the backup.

```powershell
python -m tools.check_ui
python -m tools.check_ui --training
```

### Downloading animated files

Open a saved animation or generate a new one. Save any pose keys as a copy. Use the format selector in the top toolbar to choose GLB or FBX, then press Export. GLB is built in the browser. FBX uses the same baked GLB and converts it with local Blender through POST /api/animations/{animation_id}/fbx. Conversion uses temporary files, requires embedded resources, and has a 512 MiB input limit and 240-second Blender timeout. Run python -m tools.check_ui --exports to verify both downloads with Blender in the local test workspace.

### Emotion and animation style

These are generation controls. Generate a new animation before exporting. Changing a selector leaves the loaded clip and saved history intact. Clips made before this update must be regenerated to apply the new expression layer. The studio applies deterministic upper-body offsets and motion exaggeration to the selected source before rig constraints. Neutral + Realistic preserves a retrieved clip before constraints. Pose edits act on the baked result. The bind pose bypasses the layer. The standalone checkpoint and ONNX graph do not include this studio postprocessing. Facial expression requires matching blend shapes or jaw bones.
