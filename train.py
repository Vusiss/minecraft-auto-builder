from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from callbacks import EpisodeStatsCallback, VecNormalizeCheckpointCallback
from gym_wrapper import MinecraftBuildEnv
from utils import (
    clean_build_caches,
    clean_craftground_saves,
    resolve_structure,
    select_structure_pool,
)


POOL_SIZE        = 24
TOTAL_STEPS      = 2_000_000
SAVE_FREQ        = 50_000
MAX_EP_STEPS     = 2_000
N_ENVS           = 4
PORT             = 8025
LOG_DIR          = Path("logs")
MODEL_DIR        = Path("models")
VECNORM_FILENAME = "vecnormalize.pkl"

PPO_KWARGS = dict(
    n_steps       = 2_048,
    batch_size    = 512,
    n_epochs      = 10,
    gamma         = 0.99,
    gae_lambda    = 0.95,
    clip_range    = 0.2,
    learning_rate = 3e-4,
    ent_coef      = 0.005,
    vf_coef       = 0.5,
    max_grad_norm = 0.5,
    verbose       = 1,
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.0),
)

QUICK_PROFILE = dict(
    total_steps  = 15_000,
    n_envs       = 1,
    max_ep_steps = 500,
    save_freq    = 5_000,
    ppo_overrides= dict(n_steps=512, batch_size=128),
    log_suffix   = "quick",
    model_prefix = "quick",
)

Pool = list[tuple[str, object, object]]


def make_single_env(
    pool: Pool, label: str, port: int, env_idx: int,
    max_ep_steps: int = MAX_EP_STEPS,
    log_suffix: str = "",
) -> Monitor:
    env = MinecraftBuildEnv(
        structures=[(name, tgt) for name, tgt, _ in pool],
        inventory=pool[0][2],
        max_steps=max_ep_steps,
        port=port,
    )
    tag = f"{label}_{log_suffix}_{env_idx}" if log_suffix else f"{label}_{env_idx}"
    return Monitor(env, str(LOG_DIR / tag),
                   info_keywords=("structure", "placed", "total"))


def make_vec_env(
    pool: Pool,
    label: str,
    n_envs: int = N_ENVS,
    vecnorm_path: Path | None = None,
    max_ep_steps: int = MAX_EP_STEPS,
    log_suffix: str = "",
) -> VecNormalize:
    fns = [
        (lambda i: lambda: make_single_env(pool, label, PORT + i, i, max_ep_steps, log_suffix))(i)
        for i in range(n_envs)
    ]
    vec = DummyVecEnv(fns) if n_envs == 1 else SubprocVecEnv(fns, start_method="fork")

    if vecnorm_path is not None and vecnorm_path.exists():
        env = VecNormalize.load(str(vecnorm_path), vec)
        env.training = True
        print(f"Loaded VecNormalize stats from {vecnorm_path}")
    else:
        env = VecNormalize(vec, norm_obs=False, norm_reward=False)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on Minecraft Auto-Builder")
    parser.add_argument("structures", nargs="*",
                        help="Dataset structure names and/or paths to .csv schematics "
                             f"(x,y,z,mat). Empty = automatic pool of {POOL_SIZE} structures.")
    parser.add_argument("--pool", type=int, default=None,
                        help=f"Automatic pool size when no structures are given "
                             f"(default {POOL_SIZE}; 4 in --quick).")
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps")
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel Minecraft instances")
    parser.add_argument("--resume", type=str, default=None, help="Path to saved PPO model (.zip)")
    parser.add_argument("--vecnormalize", type=str, default=None,
                        help="Path to VecNormalize stats (.pkl) used with --resume")
    parser.add_argument("--quick", action="store_true",
                        help="Short debug run (~15k steps, 1 env, short episodes)")
    args = parser.parse_args()

    pool_size = args.pool or (4 if args.quick else POOL_SIZE)
    specs = args.structures or select_structure_pool(pool_size)
    pool: Pool = []
    for spec in specs:
        inv, tgt, name = resolve_structure(spec, verbose=False)
        pool.append((name, tgt, inv))
    label = pool[0][0] if len(pool) == 1 else f"multi{len(pool)}"

    if args.quick:
        qp           = QUICK_PROFILE
        total_steps  = args.steps or qp["total_steps"]
        n_envs       = args.n_envs or qp["n_envs"]
        max_ep_steps = qp["max_ep_steps"]
        save_freq    = qp["save_freq"]
        ppo_kwargs   = {**PPO_KWARGS, **qp["ppo_overrides"]}
        log_suffix   = qp["log_suffix"]
        model_prefix = qp["model_prefix"]
    else:
        total_steps  = args.steps or TOTAL_STEPS
        n_envs       = args.n_envs or N_ENVS
        max_ep_steps = MAX_EP_STEPS
        save_freq    = SAVE_FREQ
        ppo_kwargs   = PPO_KWARGS
        log_suffix   = ""
        model_prefix = label

    LOG_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("  Minecraft Auto-Builder - " + ("QUICK DEBUG RUN" if args.quick else "Training"))
    print("=" * 60)
    print(f"  pool        : {len(pool)} structure(s)")
    for name, tgt, _ in pool:
        print(f"    - {name:<40} {tgt.total:>4} blocks  "
              f"({tgt.x_max - tgt.x_min + 1}x{tgt.y_max - tgt.y_min + 1}"
              f"x{tgt.z_max - tgt.z_min + 1})")
    print(f"  steps       : {total_steps:,}")
    print(f"  n_envs      : {n_envs}  (ports {PORT}-{PORT + n_envs - 1})")
    print(f"  max_ep_steps: {max_ep_steps:,}")
    print(f"  n_steps/upd : {ppo_kwargs['n_steps']}  (buffer = {ppo_kwargs['n_steps'] * n_envs:,})")
    print(f"  resume      : {args.resume or '-'}")
    print()

    clean_craftground_saves()
    clean_build_caches()

    vecnorm_filename = f"{model_prefix}-vecnormalize.pkl" if args.quick else VECNORM_FILENAME
    vecnorm_path = Path(args.vecnormalize) if args.vecnormalize else (MODEL_DIR / vecnorm_filename)
    env = make_vec_env(
        pool,
        label,
        n_envs=n_envs,
        vecnorm_path=vecnorm_path if args.resume else None,
        max_ep_steps=max_ep_steps,
        log_suffix=log_suffix,
    )

    tb_log_name = f"{label}-{log_suffix}" if log_suffix else label

    if args.resume:
        print(f"Resuming from: {args.resume}")
        model = PPO.load(
            args.resume,
            env=env,
            tensorboard_log=str(LOG_DIR),
            **{k: v for k, v in ppo_kwargs.items() if k != "verbose"},
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=env,
            tensorboard_log=str(LOG_DIR),
            **ppo_kwargs,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=save_freq, save_path=str(MODEL_DIR), name_prefix=model_prefix, verbose=1,
    )
    vecnorm_cb = VecNormalizeCheckpointCallback(
        save_freq=save_freq, save_path=str(MODEL_DIR / vecnorm_filename), verbose=1,
    )
    stats_cb = EpisodeStatsCallback(verbose=1)
    callbacks = CallbackList([checkpoint_cb, vecnorm_cb, stats_cb])

    print(f"\nStarting training ({total_steps:,} steps).")
    print("TensorBoard:  tensorboard --logdir logs/\n")

    try:
        model.learn(
            total_timesteps=total_steps,
            callback=callbacks,
            tb_log_name=tb_log_name,
            reset_num_timesteps=(args.resume is None),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[interrupted - saving current model]")

    final_path = MODEL_DIR / f"{model_prefix}-final"
    model.save(str(final_path))
    env.save(str(MODEL_DIR / vecnorm_filename))
    print(f"\nModel saved -> {final_path}.zip")
    print(f"VecNormalize stats -> {MODEL_DIR / vecnorm_filename}")

    env.close()


if __name__ == "__main__":
    main()
