from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import PPO

from gym_wrapper import MinecraftBuildEnv
from utils import clean_craftground_saves, load_structure


DEFAULT_STRUCTURE = "dwarven-knife"
MODEL_DIR         = Path("models")
PORT              = 8025
MAX_EP_STEPS      = 10_000


def find_model(structure: str, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            print(f"[ERROR] Model not found: {p}")
            sys.exit(1)
        return p

    candidates = [
        MODEL_DIR / f"{structure}-final.zip",
        *sorted(MODEL_DIR.glob(f"{structure}_*_steps.zip"), reverse=True),
    ]
    for c in candidates:
        if c.exists():
            return c

    print(
        f"[ERROR] No model found for '{structure}' in {MODEL_DIR}/\n"
        f"Run  python train.py {structure}  first."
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

        placed   = info.get("placed", 0)
        total    = info.get("total",  1)
        progress = placed / max(total, 1)

        print(
            f"\r  ep {episode}  step {step:>5}  "
            f"placed {placed}/{total}  "
            f"reward {total_reward:+8.2f}",
            end="",
            flush=True,
        )

        if terminated or truncated:
            print()
            break

    return total_reward, step, progress


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained Minecraft Auto-Builder agent")
    parser.add_argument("structure",    nargs="?", default=DEFAULT_STRUCTURE)
    parser.add_argument("--model",      type=str,  default=None)
    parser.add_argument("--episodes",   type=int,  default=1)
    parser.add_argument("--no-viewer",  action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    model_path = find_model(args.structure, args.model)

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
        max_steps=MAX_EP_STEPS,
        port=PORT,
        viewer=not args.no_viewer,
    )

    print(f"Loading model: {model_path}")
    model = PPO.load(str(model_path), env=env)

    deterministic = not args.stochastic
    rewards, steps, progresses = [], [], []

    try:
        for ep in range(1, args.episodes + 1):
            r, s, p = run_episode(model, env, ep, deterministic=deterministic)
            rewards.append(r)
            steps.append(s)
            progresses.append(p)
            print(
                f"  → reward={r:+.2f}  steps={s}  "
                f"progress={p*100:.1f}%  "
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
        print(f"  Successes  : {sum(1 for p in progresses if p >= 1.0)}/{len(progresses)}")

    env.close()


if __name__ == "__main__":
    main()
