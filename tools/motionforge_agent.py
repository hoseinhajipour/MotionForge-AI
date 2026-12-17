"""Repository-root entry point for the packaged MotionForge agent skill."""

from pathlib import Path
import runpy


skill_cli = (
    Path(__file__).resolve().parents[1]
    / ".agents"
    / "skills"
    / "motionforge"
    / "scripts"
    / "motionforge_agent.py"
)
if not skill_cli.is_file():
    raise SystemExit(f"MotionForge skill helper is missing: {skill_cli}")

runpy.run_path(str(skill_cli), run_name="__main__")
