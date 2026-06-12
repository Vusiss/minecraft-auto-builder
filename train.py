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
from utils import clean_build_caches, clean_craftground_saves, load_structure


DEFAULT_STRUCTURE = "feudal-japan-gate-torii"
TOTAL_STEPS       = 500_000
SAVE_FREQ         = 50_000
# 1000 zamiast 10 000: przy 10k-krokowych epizodach pełny run 500k dawał
# ~50 epizodów łącznie (≈12 spawnów na env) — głód różnorodności doświadczeń.
# Kompetentna polityka potrzebuje ~30-80 kroków/blok, więc 1000 starcza na
# całą strukturę, a resetów (nowych konfiguracji spawnu) jest 10× więcej.
MAX_EP_STEPS      = 1_000
N_ENVS            = 4      # parallel Minecraft instances; each uses PORT+i
PORT              = 8025
LOG_DIR           = Path("logs")
MODEL_DIR         = Path("models")
VECNORM_FILENAME  = "vecnormalize.pkl"

# n_steps × N_ENVS = total buffer per PPO update (2048 × 4 = 8192).
# batch_size must divide evenly into that total.
PPO_KWARGS = dict(
    n_steps      = 2_048,
    batch_size   = 512,
    n_epochs     = 10,
    gamma        = 0.99,
    gae_lambda   = 0.95,
    clip_range   = 0.2,
    learning_rate= 3e-4,
    ent_coef     = 0.005,  # niski bonus entropii — przy 0.02 dominował nad nagrodami za celowanie
    vf_coef      = 0.5,
    max_grad_norm= 0.5,
    verbose      = 1,
    # log_std_init=-1.0 (σ≈0.37 zamiast 1.0): mniejszy szum eksploracji akcji
    # ciągłych → płynniejszy obrót kamery, mniej naprzemiennego szarpania.
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.0),
)

# --quick profile: ~1/30 of full training, enough to spot reward trends and bugs.
# n_steps=512, N_ENVS=1  →  512 steps per PPO update, ~29 updates in 15 k steps.
# MAX_EP_STEPS=500 forces frequent episode resets so progress/placed signals appear fast.
# Logs and models go to logs/quick-* / models/quick-* to avoid clobbering production runs.
QUICK_PROFILE = dict(
    total_steps  = 15_000,
    n_envs       = 1,
    max_ep_steps = 500,
    save_freq    = 5_000,
    ppo_overrides= dict(n_steps=512, batch_size=128),
    log_suffix   = "quick",
    model_prefix = "quick",
)


def make_single_env(
    structure: str, port: int, env_idx: int,
    max_ep_steps: int = MAX_EP_STEPS,
    log_suffix: str = "",
) -> Monitor:
    inv, tgt = load_structure(structure)
    env = MinecraftBuildEnv(
        structure_name=structure,
        target=tgt,
        inventory=inv,
        max_steps=max_ep_steps,
        port=port,
    )
    tag = f"{structure}_{log_suffix}_{env_idx}" if log_suffix else f"{structure}_{env_idx}"
    return Monitor(env, str(LOG_DIR / tag))


def make_vec_env(
    structure: str,
    n_envs: int = N_ENVS,
    vecnorm_path: Path | None = None,
    max_ep_steps: int = MAX_EP_STEPS,
    log_suffix: str = "",
) -> VecNormalize:
    fns = [
        (lambda i: lambda: make_single_env(structure, PORT + i, i, max_ep_steps, log_suffix))(i)
        for i in range(n_envs)
    ]
    vec = DummyVecEnv(fns) if n_envs == 1 else SubprocVecEnv(fns, start_method="fork")

    if vecnorm_path is not None and vecnorm_path.exists():
        env = VecNormalize.load(str(vecnorm_path), vec)
        env.training = True
        print(f"Loaded VecNormalize stats from {vecnorm_path}")
    else:
        # Bez normalizacji nagród: skala jest projektowana ręcznie, a dzielenie
        # przez std zwrotów (tło ~0.02/krok) wielokrotnie wzmacniało kary na
        # starcie treningu. (Dawny warunek „clip_reward > R_COMPLETION" niczego
        # nie gwarantował — clip działa już PO normalizacji.)
        env = VecNormalize(vec, norm_obs=False, norm_reward=False)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on Minecraft Auto-Builder")
    parser.add_argument("structure",      nargs="?", default=DEFAULT_STRUCTURE)
    parser.add_argument("--steps",        type=int,  default=None,
                        help="Override total training steps")
    parser.add_argument("--n-envs",       type=int,  default=None,
                        help="Number of parallel Minecraft instances")
    parser.add_argument("--resume",       type=str,  default=None,
                        help="Path to saved PPO model (.zip)")
    parser.add_argument("--vecnormalize", type=str,  default=None,
                        help="Path to VecNormalize stats (.pkl) used with --resume")
    parser.add_argument("--quick",        action="store_true",
                        help="Short debug run (~15 k steps, 1 env, short episodes) "
                             "to spot trends and bugs without waiting for full training")
    args = parser.parse_args()

    # Resolve effective hyperparameters (--quick sets defaults, explicit flags override).
    if args.quick:
        qp          = QUICK_PROFILE
        total_steps = args.steps  or qp["total_steps"]
        n_envs      = args.n_envs or qp["n_envs"]
        max_ep_steps= qp["max_ep_steps"]
        save_freq   = qp["save_freq"]
        ppo_kwargs  = {**PPO_KWARGS, **qp["ppo_overrides"]}
        log_suffix  = qp["log_suffix"]
        model_prefix= qp["model_prefix"]
    else:
        total_steps = args.steps  or TOTAL_STEPS
        n_envs      = args.n_envs or N_ENVS
        max_ep_steps= MAX_EP_STEPS
        save_freq   = SAVE_FREQ
        ppo_kwargs  = PPO_KWARGS
        log_suffix  = ""
        model_prefix= args.structure

    LOG_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    if args.quick:
        print("  Minecraft Auto-Builder — QUICK DEBUG RUN")
    else:
        print("  Minecraft Auto-Builder — Training")
    print("=" * 60)
    print(f"  structure   : {args.structure}")
    print(f"  steps       : {total_steps:,}")
    print(f"  n_envs      : {n_envs}  (ports {PORT}–{PORT + n_envs - 1})")
    print(f"  max_ep_steps: {max_ep_steps:,}")
    print(f"  n_steps/upd : {ppo_kwargs['n_steps']}  "
          f"(buffer = {ppo_kwargs['n_steps'] * n_envs:,})")
    print(f"  resume      : {args.resume or '—'}")
    if args.quick:
        updates = total_steps // (ppo_kwargs["n_steps"] * n_envs)
        print(f"\n  [quick mode] ~{updates} PPO updates, "
              f"episodes capped at {max_ep_steps} steps")
        print(f"  Logs  → logs/{log_suffix}-*")
        print(f"  Model → models/{model_prefix}-*")
    print()

    clean_craftground_saves()
    clean_build_caches()

    vecnorm_filename = f"{model_prefix}-vecnormalize.pkl" if args.quick else VECNORM_FILENAME
    vecnorm_path = Path(args.vecnormalize) if args.vecnormalize else (
        MODEL_DIR / vecnorm_filename
    )
    env = make_vec_env(
        args.structure,
        n_envs=n_envs,
        vecnorm_path=vecnorm_path if args.resume else None,
        max_ep_steps=max_ep_steps,
        log_suffix=log_suffix,
    )

    tb_log_name = f"{args.structure}-{log_suffix}" if log_suffix else args.structure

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
        save_freq   = save_freq,
        save_path   = str(MODEL_DIR),
        name_prefix = model_prefix,
        verbose     = 1,
    )
    vecnorm_cb = VecNormalizeCheckpointCallback(
        save_freq = save_freq,
        save_path = str(MODEL_DIR / vecnorm_filename),
        verbose   = 1,
    )
    stats_cb  = EpisodeStatsCallback(verbose=1)
    callbacks = CallbackList([checkpoint_cb, vecnorm_cb, stats_cb])

    print(f"\nStarting training ({total_steps:,} steps).")
    print(f"TensorBoard:  tensorboard --logdir logs/\n")

    try:
        model.learn(
            total_timesteps     = total_steps,
            callback            = callbacks,
            tb_log_name         = tb_log_name,
            reset_num_timesteps = (args.resume is None),
            progress_bar        = True,
        )
    except KeyboardInterrupt:
        print("\n[interrupted — saving current model]")

    final_path = MODEL_DIR / f"{model_prefix}-final"
    model.save(str(final_path))
    env.save(str(MODEL_DIR / vecnorm_filename))
    print(f"\nModel saved → {final_path}.zip")
    print(f"VecNormalize stats → {MODEL_DIR / vecnorm_filename}")

    env.close()


if __name__ == "__main__":
    main()
