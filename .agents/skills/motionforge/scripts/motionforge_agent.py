"""Small standard-library client for MotionForge's local agent API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


DEFAULT_API = os.environ.get("MOTIONFORGE_API", "http://127.0.0.1:8010/api")
PLAYER_CONTROLLER = (
    ("idle", "Standing Idle"),
    ("walk", "Normal Walk"),
    ("run", "Run Forward"),
    ("jump", "Jump Up"),
    ("crouched_idle", "Crouch Idle"),
    ("crouched_walk", "Crouched Walk"),
    ("dead", "Death From Standing Idle"),
)


class MotionForgeError(RuntimeError):
    pass


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def request(self, path: str, payload: dict[str, Any] | None = None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.base + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                result = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(detail)
                detail = str(parsed.get("detail", detail))
            except json.JSONDecodeError:
                pass
            raise MotionForgeError(f"HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise MotionForgeError(
                f"Cannot reach MotionForge at {self.base}. Start it with scripts\\start_local.ps1."
            ) from error
        try:
            return json.loads(result)
        except json.JSONDecodeError as error:
            raise MotionForgeError("MotionForge returned an invalid JSON response.") from error

    def import_character(self, source: Path):
        boundary = "----MotionForge" + uuid.uuid4().hex
        filename = source.name.replace('"', "_")
        file_data = source.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: model/gltf-binary\r\n\r\n"
        ).encode("utf-8") + file_data + f"\r\n--{boundary}--\r\n".encode("ascii")
        request = urllib.request.Request(
            self.base + "/characters/import",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            try:
                detail = str(json.loads(detail).get("detail", detail))
            except json.JSONDecodeError:
                pass
            raise MotionForgeError(f"HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise MotionForgeError(
                f"Cannot reach MotionForge at {self.base}. Start it with scripts\\start_local.ps1."
            ) from error


def _resolve_ids(client: Client, character_id: str, project_id: str | None):
    characters = client.request("/characters").get("characters", [])
    character = next((item for item in characters if item["id"] == character_id), None)
    if character is None:
        raise MotionForgeError(f"No imported character has id {character_id!r}.")
    if project_id:
        projects = client.request("/projects").get("projects", [])
        project = next((item for item in projects if item["id"] == project_id), None)
        if not project or project.get("character_id") != character_id:
            raise MotionForgeError("The selected project does not belong to this character.")
        return character, project_id
    default_project = character.get("manifest", {}).get("default_project_id")
    if default_project:
        return character, default_project
    projects = client.request("/projects").get("projects", [])
    project = next((item for item in projects if item.get("character_id") == character_id), None)
    if not project:
        raise MotionForgeError("This character has no project. Create one in the editor first.")
    return character, project["id"]


def _summary(motion: dict[str, Any], prompt: str):
    keys = (
        "id", "character_id", "project_id", "duration", "requested_duration", "fps",
        "speed", "frame_count", "provider", "provider_status", "source_dataset_id",
        "available_channels", "timeline", "fridge", "lounge", "warnings", "npz_path",
    )
    return {"prompt": prompt, **{key: motion[key] for key in keys if key in motion}}


def _request_payload(args, character_id: str, project_id: str, prompt: str):
    return {
        "character_id": character_id,
        "project_id": project_id,
        "prompt": prompt,
        "duration": args.duration,
        "fps": args.fps,
        "speed": args.speed,
        "emotion": args.emotion,
        "emotion_intensity": args.emotion_intensity,
        "style": args.style,
        "body_animation": not args.no_body,
        "facial_animation": not args.no_face,
        "hand_animation": not args.no_hands,
        "root_motion": args.root_motion,
        "use_neural_model": args.neural_model,
        "gen2": args.gen2,
        "constraints": not args.no_constraints,
        "seamless_loop": args.loop,
        "seed": args.seed,
    }


def _emit(result: Any, destination: str | None):
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if destination:
        path = Path(destination).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
        print(json.dumps({"saved_manifest": str(path), "result": result}, ensure_ascii=False, indent=2))
    else:
        print(rendered)


def _add_connection(parser):
    parser.add_argument("--api-base", default=DEFAULT_API, help="Local API base URL")


def _add_generation_options(parser, *, duration=4.0):
    parser.add_argument("--character-id", required=True)
    parser.add_argument("--project-id")
    parser.add_argument("--duration", type=float, default=duration)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--emotion", default="Neutral")
    parser.add_argument("--emotion-intensity", type=float, default=0.6)
    parser.add_argument("--style", default="realistic")
    parser.add_argument("--gen2", choices=("gen25", "guided", "text"))
    parser.add_argument("--neural-model", action="store_true")
    parser.add_argument("--root-motion", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--no-hands", action="store_true")
    parser.add_argument("--no-face", action="store_true")
    parser.add_argument("--no-body", action="store_true")
    parser.add_argument("--no-constraints", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Write the compact result manifest to this JSON file")


def run(args):
    client = Client(args.api_base)
    if args.command == "status":
        _emit({
            "capabilities": client.request("/agent/capabilities"),
            "health": client.request("/system/health"),
            "training": client.request("/training/status"),
        }, args.output)
        return
    if args.command == "characters":
        _emit(client.request("/characters").get("characters", []), args.output)
        return
    if args.command == "projects":
        items = client.request("/projects").get("projects", [])
        if args.character_id:
            items = [item for item in items if item.get("character_id") == args.character_id]
        _emit(items, args.output)
        return
    if args.command == "import-character":
        source = Path(args.file).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() != ".glb":
            raise MotionForgeError("Choose an existing .glb character file.")
        _emit(client.import_character(source), args.output)
        return

    character, project_id = _resolve_ids(client, args.character_id, args.project_id)
    if args.command == "generate":
        motion = client.request("/animations/generate", _request_payload(
            args, character["id"], project_id, args.prompt,
        ))
        _emit(_summary(motion, args.prompt), args.output)
        return
    if args.command == "generate-set":
        results = []
        for action, prompt in PLAYER_CONTROLLER:
            payload = _request_payload(args, character["id"], project_id, prompt)
            payload["seamless_loop"] = args.loop or action in {
                "idle", "walk", "run", "crouched_idle", "crouched_walk",
            }
            payload["seed"] = args.seed + len(results)
            motion = client.request("/animations/generate", payload)
            results.append({"action": action, **_summary(motion, prompt)})
        _emit({
            "character_id": character["id"], "character_name": character["name"],
            "project_id": project_id, "preset": args.preset, "animations": results,
        }, args.output)
        return
    if args.command == "sequence":
        segments = []
        for raw in args.step:
            try:
                start_text, end_text, prompt = raw.split(":", 2)
                segment = {"start": float(start_text), "end": float(end_text), "prompt": prompt.strip()}
            except (ValueError, TypeError) as error:
                raise MotionForgeError(
                    f"Invalid step {raw!r}. Use START:END:PROMPT, for example 0:2:walk forward."
                ) from error
            if (not segment["prompt"] or segment["start"] < 0 or
                    segment["end"] <= segment["start"] or segment["end"] > 60):
                raise MotionForgeError(f"Invalid step {raw!r}: use a valid time range within 60 seconds.")
            segments.append(segment)
        if not segments:
            raise MotionForgeError("Add at least one --step START:END:PROMPT.")
        args.duration = max(args.duration, *(item["end"] for item in segments))
        first_prompt = segments[0]["prompt"]
        payload = _request_payload(args, character["id"], project_id, first_prompt)
        payload["segments"] = segments
        motion = client.request("/animations/generate", payload)
        _emit(_summary(motion, " → ".join(item["prompt"] for item in segments)), args.output)
        return
    raise MotionForgeError(f"Unknown command: {args.command}")


def main():
    parser = argparse.ArgumentParser(description="Use the local MotionForge API from an AI agent.")
    commands = parser.add_subparsers(dest="command", required=True)

    status = commands.add_parser("status", help="Read health, model readiness, and agent capabilities")
    _add_connection(status)
    status.add_argument("--output")

    characters = commands.add_parser("characters", help="List imported characters and default projects")
    _add_connection(characters)
    characters.add_argument("--output")

    projects = commands.add_parser("projects", help="List projects")
    _add_connection(projects)
    projects.add_argument("--character-id")
    projects.add_argument("--output")

    import_character = commands.add_parser("import-character", help="Import a local rigged GLB")
    _add_connection(import_character)
    import_character.add_argument("file")
    import_character.add_argument("--output")

    generate = commands.add_parser("generate", help="Generate and save one motion clip")
    _add_connection(generate)
    _add_generation_options(generate)
    generate.add_argument("--prompt", required=True)

    player = commands.add_parser("generate-set", help="Create the seven player-controller clips")
    _add_connection(player)
    _add_generation_options(player, duration=3.0)
    player.add_argument("--preset", choices=("player-controller",), default="player-controller")

    sequence = commands.add_parser("sequence", help="Generate a timeline from timed prompt steps")
    _add_connection(sequence)
    _add_generation_options(sequence)
    sequence.add_argument("--step", action="append", default=[], metavar="START:END:PROMPT")

    args = parser.parse_args()
    try:
        run(args)
    except MotionForgeError as error:
        parser.exit(2, f"motionforge: {error}\n")


if __name__ == "__main__":
    main()
