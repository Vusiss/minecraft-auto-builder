"""Core inference logic shared by the CLI and the GUI.

Heavy dependencies (torch / stable-baselines3 / craftground) are imported lazily
inside the functions that need them, so this module stays cheap to import.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

DEFAULT_STRUCTURE = "small-industrial-crane"
MODEL_DIR         = Path("models")
PORT              = 8025
MAX_EP_STEPS      = 20_000
QUICK_EP_STEPS    = 500

# The general model we always build with. The old per-structure models were
# trained on a different observation/action space and no longer load.
MULTI_MODEL = MODEL_DIR / "multi24-final.zip"


def multi_model_path() -> Path | None:
    """Path to the multi24 model, falling back to the newest multi*-final."""
    if MULTI_MODEL.exists():
        return MULTI_MODEL
    cands = sorted(MODEL_DIR.glob("multi*-final.zip"), reverse=True)
    return cands[0] if cands else None


def find_model(structure: str, explicit: str | None, quick: bool = False) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            print(f"[ERROR] Model not found: {p}")
            sys.exit(1)
        return p

    prefix = "quick" if quick else structure
    candidates = [
        MODEL_DIR / f"{prefix}-final.zip",
        *sorted(MODEL_DIR.glob(f"{prefix}_*_steps.zip"), reverse=True),
        *sorted(MODEL_DIR.glob("multi*-final.zip"), reverse=True),
        *sorted(MODEL_DIR.glob("multi*_steps.zip"), reverse=True),
    ]
    for c in candidates:
        if c.exists():
            return c

    hint = "python train.py --quick" if quick else f"python train.py {structure}"
    print(
        f"[ERROR] No {'quick ' if quick else ''}model found for '{structure}' in {MODEL_DIR}/\n"
        f"Run  {hint}  first."
    )
    sys.exit(1)


def run_episode(model, env, episode, deterministic=True, delay=0.0):
    obs, _ = env.reset()
    total_reward = 0.0
    step = 0

    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        if delay > 0.0:
            time.sleep(delay)
        total_reward += reward
        step += 1

        placed = info.get("placed", 0)
        total = info.get("total", 1)
        skipped = info.get("skipped", 0)
        progress = placed / max(total, 1)

        print(
            f"\r  ep {episode}  step {step:>5}  "
            f"placed {placed}/{total} (skipped={skipped})  "
            f"reward {total_reward:+8.2f}",
            end="",
            flush=True,
        )

        if terminated or truncated:
            print()
            break

    pos = env._prev_obs.position if env._prev_obs is not None else None
    if pos is not None:
        print(
            f"  final pos  : x={pos.x:.2f}  y={pos.y:.2f}  z={pos.z:.2f}"
            f"  yaw={pos.yaw:.1f}  pitch={pos.pitch:.1f}"
        )
    return total_reward, step, progress, skipped


def run_cli(args) -> None:
    from stable_baselines3 import PPO

    from gym_wrapper import MinecraftBuildEnv
    from utils import clean_craftground_saves, resolve_structure

    structure = args.structure or DEFAULT_STRUCTURE

    print("Loading structure...")
    inv, tgt, name = resolve_structure(structure)

    # Always build with multi24 unless --quick or an explicit --model is given.
    if args.quick or args.model:
        model_path = find_model(name, args.model, quick=args.quick)
    else:
        model_path = multi_model_path()
        if model_path is None:
            print(f"[ERROR] No multi24 model in {MODEL_DIR}/  (train: python train.py)")
            sys.exit(1)
    max_ep_steps = QUICK_EP_STEPS if args.quick else MAX_EP_STEPS

    print("=" * 60)
    print("  Minecraft Auto-Builder - Inference")
    print("=" * 60)
    print(f"  structure  : {name}  ({tgt.total} blocks)")
    print(f"  model      : {model_path}")
    print(f"  episodes   : {args.episodes}")
    print()

    clean_craftground_saves()

    env = MinecraftBuildEnv(
        structure_name=name,
        target=tgt,
        inventory=inv,
        max_steps=max_ep_steps,
        port=PORT,
        viewer=not args.no_viewer,
    )

    print(f"Loading model: {model_path}")
    model = PPO.load(str(model_path), env=env)

    deterministic = not args.stochastic
    rewards, steps, progresses, skips = [], [], [], []

    try:
        for ep in range(1, args.episodes + 1):
            r, s, p, sk = run_episode(model, env, ep, deterministic=deterministic, delay=args.delay)
            rewards.append(r)
            steps.append(s)
            progresses.append(p)
            skips.append(sk)
            print(
                f"  -> reward={r:+.2f}  steps={s}  progress={p*100:.1f}%  "
                f"skipped={sk}  {'SUCCESS' if p >= 1.0 else 'incomplete'}"
            )
    except KeyboardInterrupt:
        print("\n[stopped by user]")

    if rewards:
        print(f"\n{'-' * 40}")
        print(f"  Episodes   : {len(rewards)}")
        print(f"  Avg reward : {sum(rewards) / len(rewards):+.2f}")
        print(f"  Avg steps  : {sum(steps) / len(steps):.0f}")
        print(f"  Avg progr. : {sum(progresses) / len(progresses) * 100:.1f}%")
        print(f"  Successes  : {sum(1 for p in progresses if p >= 1.0)}/{len(progresses)}")

    env.close()
