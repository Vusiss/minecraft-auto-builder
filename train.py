from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from callbacks import EpisodeStatsCallback
from gym_wrapper import MinecraftBuildEnv
from utils import clean_craftground_saves, load_structure


DEFAULT_STRUCTURE = "dwarven-knife"
TOTAL_STEPS       = 500_000
SAVE_FREQ         = 50_000
MAX_EP_STEPS      = 10_000
PORT              = 8025
LOG_DIR           = Path("logs")
MODEL_DIR         = Path("models")

PPO_KWARGS = dict(
    n_steps      = 2_048,
    batch_size   = 64,
    n_epochs     = 10,
    gamma        = 0.99,
    gae_lambda   = 0.95,
    clip_range   = 0.2,
    learning_rate= 3e-4,
    ent_coef     = 0.01,
    vf_coef      = 0.5,
    max_grad_norm= 0.5,
    verbose      = 1,
)


def make_env(structure: str, viewer: bool = False) -> Monitor:
    inv, tgt = load_structure(structure)
    env = MinecraftBuildEnv(
        structure_name=structure,
        target=tgt,
        inventory=inv,
        max_steps=MAX_EP_STEPS,
        port=PORT,
        viewer=viewer,
    )
    return Monitor(env, str(LOG_DIR / structure))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on Minecraft Auto-Builder")
    parser.add_argument("structure", nargs="?", default=DEFAULT_STRUCTURE)
    parser.add_argument("--steps",   type=int,  default=TOTAL_STEPS)
    parser.add_argument("--resume",  type=str,  default=None)
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("  Minecraft Auto-Builder — Training")
    print("=" * 60)
    print(f"  structure : {args.structure}")
    print(f"  steps     : {args.steps:,}")
    print(f"  resume    : {args.resume or '—'}")
    print()

    clean_craftground_saves()

    env = make_env(args.structure)

    if args.resume:
        print(f"Resuming from: {args.resume}")
        model = PPO.load(
            args.resume,
            env=env,
            tensorboard_log=str(LOG_DIR),
            **{k: v for k, v in PPO_KWARGS.items() if k != "verbose"},
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=env,
            tensorboard_log=str(LOG_DIR),
            **PPO_KWARGS,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq   = SAVE_FREQ,
        save_path   = str(MODEL_DIR),
        name_prefix = args.structure,
        verbose     = 1,
    )
    stats_cb  = EpisodeStatsCallback(verbose=1)
    callbacks = CallbackList([checkpoint_cb, stats_cb])

    print(f"\nStarting training ({args.steps:,} steps).")
    print(f"TensorBoard:  tensorboard --logdir logs/\n")

    try:
        model.learn(
            total_timesteps     = args.steps,
            callback            = callbacks,
            tb_log_name         = args.structure,
            reset_num_timesteps = (args.resume is None),
            progress_bar        = True,
        )
    except KeyboardInterrupt:
        print("\n[interrupted — saving current model]")

    final_path = MODEL_DIR / f"{args.structure}-final"
    model.save(str(final_path))
    print(f"\nModel saved → {final_path}.zip")

    env.close()


if __name__ == "__main__":
    main()
