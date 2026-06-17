"""Auto-enter the flake.nix dev shell when heavy deps aren't importable.

Stdlib-only on purpose: this runs *before* numpy / pygame / torch are imported,
all of which fail outside `nix develop` (missing libstdc++ / LD_LIBRARY_PATH).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _deps_ok() -> bool:
    import importlib.util
    if importlib.util.find_spec("stable_baselines3") is None:
        return False
    try:
        import numpy  # noqa: F401 — canary that needs the nix LD_LIBRARY_PATH
        return True
    except Exception:
        return False


def maybe_reexec_into_nix() -> None:
    """Replace this process with `nix develop … -c python run.py` if needed."""
    if os.environ.get("MCB_NIX") == "1" or "--no-nix" in sys.argv:
        return
    if _deps_ok():
        return

    nix = shutil.which("nix")
    root = Path(__file__).resolve().parent.parent  # src/ -> project root
    if not nix or not (root / "flake.nix").exists():
        return  # nothing we can do — let the real ImportError explain it

    print(">>> Dependencies missing in this shell — entering 'nix develop' "
          "(flake.nix)...\n"
          ">>> First run may take a while (it sets up the venv).", flush=True)
    os.environ["MCB_NIX"] = "1"
    cmd = [nix, "develop", str(root), "--command",
           "python", str(root / "run.py"), *sys.argv[1:]]
    try:
        os.execvp(nix, cmd)
    except OSError as e:  # pragma: no cover
        print(f">>> Failed to enter nix develop: {e}", file=sys.stderr)
