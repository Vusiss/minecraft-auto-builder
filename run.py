from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import PPO

from gym_wrapper import MinecraftBuildEnv
from utils import clean_craftground_saves, load_structure


DEFAULT_STRUCTURE = "feudal-japan-gate-torii"
MODEL_DIR         = Path("models")
PORT              = 8025
MAX_EP_STEPS      = 10_000
QUICK_EP_STEPS    = 500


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


def run_episode(
    model: PPO,
    env: MinecraftBuildEnv,
    episode: int,
    deterministic: bool = True,
) -> tuple[float, int, float]:
    obs, _ = env.reset()
    total_reward = 0.0
    step         = 0

    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step         += 1

        placed     = info.get("placed",     0)
        placed_any = info.get("placed_any", 0)
        total      = info.get("total",      1)
        progress   = placed / max(total, 1)

        print(
            f"\r  ep {episode}  step {step:>5}  "
            f"placed {placed}/{total} (any={placed_any})  "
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
            f"  yaw={pos.yaw:.1f}°  pitch={pos.pitch:.1f}°"
        )

    return total_reward, step, progress, placed_any


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained Minecraft Auto-Builder agent")
    parser.add_argument("structure",    nargs="?", default=DEFAULT_STRUCTURE)
    parser.add_argument("--model",      type=str,  default=None)
    parser.add_argument("--episodes",   type=int,  default=1)
    parser.add_argument("--no-viewer",  action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--quick",      action="store_true",
                        help="Load the quick-debug model (models/quick-*) "
                             "and cap episodes at 500 steps")
    args = parser.parse_args()

    model_path = find_model(args.structure, args.model, quick=args.quick)
    max_ep_steps = QUICK_EP_STEPS if args.quick else MAX_EP_STEPS

    print("=" * 60)
    print("  Minecraft Auto-Builder — Inference")
    print("=" * 60)
    print(f"  structure  : {args.structure}")
    print(f"  model      : {model_path}")
    print(f"  episodes   : {args.episodes}")
    print()

    clean_craftground_saves()

    print("Loading structure...")
    inv, tgt = load_structure(args.structure)

    env = MinecraftBuildEnv(
        structure_name=args.structure,
        target=tgt,
        inventory=inv,
        max_steps=max_ep_steps,
        port=PORT,
        viewer=not args.no_viewer,
    )

    print(f"Loading model: {model_path}")
    model = PPO.load(str(model_path), env=env)

    deterministic = not args.stochastic
    rewards, steps, progresses, placed_anys = [], [], [], []

    try:
        for ep in range(1, args.episodes + 1):
            r, s, p, pa = run_episode(model, env, ep, deterministic=deterministic)
            rewards.append(r)
            steps.append(s)
            progresses.append(p)
            placed_anys.append(pa)
            print(
                f"  → reward={r:+.2f}  steps={s}  "
                f"progress={p*100:.1f}%  placed_any={pa}  "
                f"{'SUCCESS' if p >= 1.0 else 'incomplete'}"
            )
    except KeyboardInterrupt:
        print("\n[stopped by user]")

    if rewards:
        print(f"\n{'─'*40}")
        print(f"  Episodes   : {len(rewards)}")
        print(f"  Avg reward : {sum(rewards)/len(rewards):+.2f}")
        print(f"  Avg steps  : {sum(steps)/len(steps):.0f}")
        print(f"  Avg progr. : {sum(progresses)/len(progresses)*100:.1f}%")
        print(f"  Avg any pos: {sum(placed_anys)/len(placed_anys):.1f} blocks")
        print(f"  Successes  : {sum(1 for p in progresses if p >= 1.0)}/{len(progresses)}")

    env.close()


if __name__ == "__main__":
    main()
