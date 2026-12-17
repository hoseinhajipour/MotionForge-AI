---
name: motionforge
description: Import rigged GLB characters, generate 3D character animation sets and timed cutscene motion with MotionForge AI, review clips, and export animated GLB or FBX. Use when an agent needs local text-to-animation or character motion tools.
compatibility: Requires the local MotionForge API; Python 3 for the bundled helper. Supports Codex, Claude Code, and Gemini CLI.
metadata:
  version: "0.2.0"
---

# MotionForge local animation skill

MotionForge is a local character animation tool. It stores projects, characters, trained motion clips, and generated animation data on this computer. Use the local API for reliable generation and the editor for reviewing, posing, playback, and baked 3D file export.

This package follows the open Agent Skills `SKILL.md` format. Its bundled helper is `scripts/motionforge_agent.py`, relative to the directory containing this file. Resolve that directory from the active skill path before invoking the helper. In the MotionForge repository itself, the same helper is available as `python tools/motionforge_agent.py`.

In the commands below, replace `<SKILL_DIR>` with the installed skill directory: `.agents/skills/motionforge` for Codex or Gemini CLI, or `.claude/skills/motionforge` for Claude Code. For a user-wide install, use the matching directory under `%USERPROFILE%`.

## Start and inspect

From the MotionForge repository root, start the API and editor:

```powershell
.\scripts\start_local.ps1
```

- Editor: `http://127.0.0.1:5173`
- API reference: `http://127.0.0.1:8010/docs`
- Agent capabilities: `http://127.0.0.1:8010/api/agent/capabilities`

Check services and trained providers before choosing a generation mode. From this repository's root:

```powershell
python "<SKILL_DIR>\scripts\motionforge_agent.py" status
python "<SKILL_DIR>\scripts\motionforge_agent.py" characters
python "<SKILL_DIR>\scripts\motionforge_agent.py" projects
```

The Python helper uses only the standard library. Pass `--api-base` if the local API uses another address. A skill installed in another project still calls the same local MotionForge API; its bundled helper remains next to its installed `SKILL.md`. For a character that is not already imported:

```powershell
python "<SKILL_DIR>\scripts\motionforge_agent.py" import-character "C:\path\to\hero.glb"
```

Import accepts rigged `.glb` files. Its response includes the character ID and default project ID. Ask for the character list if an ID is not in the conversation.

## Generate a player controller set

Create these seven saved clips for one imported character:

```powershell
python "<SKILL_DIR>\scripts\motionforge_agent.py" generate-set `
  --character-id CHARACTER_ID `
  --project-id PROJECT_ID `
  --gen2 gen25 `
  --fps 30 `
  --duration 3 `
  --output storage/agent_exports/player-controller.json
```

The preset creates standing idle, walk, run, jump, crouch idle, crouched walk, and death clips. It saves each clip to the selected character's project history. Use `--style`, `--emotion`, `--speed`, `--root-motion`, `--seed`, `--no-face`, or `--no-hands` to change the set. Omit `--gen2 gen25` to use clip retrieval with procedural fallback. Gen 2.5 needs to show `ready: true` in `status`.

For a single motion, use the exact source clip label when it is known:

```powershell
python "<SKILL_DIR>\scripts\motionforge_agent.py" generate `
  --character-id CHARACTER_ID `
  --project-id PROJECT_ID `
  --prompt "Crouched Walk" `
  --gen2 gen25 `
  --duration 3 `
  --loop
```

## Generate a timed sequence

Use the sequence command to set the timing of each prompt segment:

```powershell
python "<SKILL_DIR>\scripts\motionforge_agent.py" sequence `
  --character-id CHARACTER_ID `
  --project-id PROJECT_ID `
  --gen2 gen25 `
  --step "0:2:walk forward" `
  --step "2:3.5:open the refrigerator" `
  --step "3.5:5:reach for a bottle" `
  --step "5:6:close the refrigerator" `
  --step "6:8:walk to the sofa" `
  --step "8:10:sit down" `
  --step "10:15:watch television and laugh" `
  --root-motion
```

Each step becomes a saved part of one timeline. Motion clips are retrieved locally and transitions are blended. For a free-form prompt with an optional scene setup, call `generate` directly with the full prompt and `--gen2 gen25`. Scenes that need a refrigerator, bottle, or sofa prop currently depend on the built-in scenario planner and a compatible rig; review the saved preview for the exact sequence and prop behavior before using it as a final cutscene. A custom prompt cannot infer arbitrary object geometry or guarantee hand contact.

## Review and export

Open the editor, select the same character and project, then select the generated clip from project history. Use the timeline and pose editor to inspect or adjust it. Choose **GLB** or **FBX** in the top toolbar and select **Export**. FBX export requires Blender.

`POST /api/exports/glb` is a source-character package with a canonical motion sidecar, not a baked animated GLB. Use the editor's **Export GLB** button for an animated GLB with tracks. The generation response provides the animation ID, project ID, provider, timeline, warnings, and local NPZ path. `GET /api/animations/{animation_id}` returns the saved motion channels and metadata.

## API pattern

Agents can call the FastAPI endpoints directly. Resolve a character and its project first, then `POST /api/animations/generate` with JSON like:

```json
{
  "character_id": "CHARACTER_ID",
  "project_id": "PROJECT_ID",
  "prompt": "walk forward then jump",
  "duration": 5,
  "fps": 30,
  "speed": 1,
  "style": "realistic",
  "emotion": "Neutral",
  "body_animation": true,
  "facial_animation": true,
  "hand_animation": true,
  "root_motion": true,
  "gen2": "gen25"
}
```

Use `segments: [{"start": 0, "end": 2, "prompt": "walk"}, ...]` for an explicitly timed timeline. Keep sequences to eight actions or fewer. Use `GET /api/projects/{project_id}/animations` to retrieve IDs and history, and `GET /api/animations/{animation_id}` to read the full saved motion.

## Local model guidance

- `library` retrieves a suitable local clip and uses procedural motion when there is no reliable match.
- `gen25` plans one-to-eight action sequences from local clip references and applies the local contact model. It can return an error when the prompt has no reliable guide.
- `guided` and `text` require a trained Gen 2 checkpoint; text mode is experimental.
- Keep `root_motion` enabled for travel through the scene. Disable it for in-place controller cycles.
- Facial movement only appears when the imported rig has matching blend shapes or face bones.
- Check the response's `provider`, `warnings`, `timeline`, and the preview before exporting.
