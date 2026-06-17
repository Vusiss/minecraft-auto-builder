#!/usr/bin/env python3
"""Minecraft Auto-Builder — entry point.

Run with no arguments to open the pygame control panel (pick a structure, press
RUN, watch the agent build it live). Pass a structure name (or --cli) for the
original headless inference loop.

If the heavy dependencies are not importable in the current shell, the script
re-executes itself inside `nix develop` (flake.nix) first — so plain
`python run.py` just works.

  python run.py                       # GUI control panel
  python run.py dwarven-knife         # CLI, one episode
  python run.py --gui                 # force GUI
  python run.py mybuild.csv --cli     # CLI from a CSV schematic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nix_entry import maybe_reexec_into_nix

# Enter the flake dev shell *before* importing anything heavy (script use only).
if __name__ == "__main__":
    maybe_reexec_into_nix()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run trained Minecraft Auto-Builder agent")
    parser.add_argument("structure", nargs="?", default=None,
                        help="Dataset structure name or path to a .csv schematic "
                             "(x,y,z,mat). Omit to open the GUI.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="Load the quick-debug model (models/quick-*), cap episodes at 500 steps")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Pause between steps in seconds (e.g. 0.05)")
    parser.add_argument("--gui", action="store_true", help="Force the GUI control panel")
    parser.add_argument("--cli", action="store_true", help="Force the headless CLI runner")
    parser.add_argument("--no-nix", action="store_true",
                        help="Do not auto-enter 'nix develop' (assume deps are present)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.gui or (args.structure is None and not args.cli):
        from gui_panel import gui_main
        gui_main(args)
    else:
        from runner import run_cli
        run_cli(args)


if __name__ == "__main__":
    main()
