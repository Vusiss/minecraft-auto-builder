# train.py

PPO training entry point. Depends on [utils](utils.md), [gym_wrapper](gym_wrapper.md),
[callbacks](callbacks.md), `stable_baselines3`.

## Usage

```bash
python train.py                          # automatic pool of POOL_SIZE structures
python train.py army-truck small-cat-statue   # explicit dataset names
python train.py my_schematic.csv         # a custom CSV schematic
python train.py --pool 12                # change automatic pool size
python train.py --steps 1000000
python train.py --resume models/multi24_400000_steps.zip --vecnormalize models/vecnormalize.pkl
python train.py --quick                  # short debug run (15k steps, 1 env)
```

Positional `structures` accepts dataset names and/or `.csv` paths; empty means an automatic
pool from `select_structure_pool`. The run label is the structure name for a single
structure, otherwise `multi<N>`.

## Key constants

`POOL_SIZE=24`, `TOTAL_STEPS=2_000_000`, `SAVE_FREQ=50_000`, `MAX_EP_STEPS=2_000`,
`N_ENVS=4`, `PORT=8025`. `PPO_KWARGS`: `n_steps=2048`, `batch_size=512`, `n_epochs=10`,
`gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `learning_rate=3e-4`, `ent_coef=0.005`,
`vf_coef=0.5`, `max_grad_norm=0.5`, `policy_kwargs` 256x256 pi/vf with `log_std_init=-1.0`.
`QUICK_PROFILE` overrides these for a fast debug run.

## Flow

1. Resolve the structure pool (loaded once in the parent process; `fork` shares it with the
   subprocess envs).
2. Build `N_ENVS` `MinecraftBuildEnv` instances (each on `PORT+i`), wrapped in `Monitor`
   (with `info_keywords=("structure","placed","total")`) and `VecNormalize`
   (`norm_obs=False`, `norm_reward=False`).
3. `clean_craftground_saves()` + `clean_build_caches()`.
4. Create a fresh PPO model, or load `--resume`.
5. Attach `CheckpointCallback`, `VecNormalizeCheckpointCallback`, `EpisodeStatsCallback`.
6. `model.learn(...)`. Ctrl-C aborts but still saves.

## Outputs

`models/<label>_<N>_steps.zip` (checkpoints), `models/<label>-final.zip`,
`models/vecnormalize.pkl`, `logs/<label>...` (TensorBoard; `tensorboard --logdir logs/`).

## Notes

- The observation is 15-dimensional and the action space is `Box(3,)`; models trained on a
  different layout are not loadable — train fresh rather than `--resume` across such changes.
- For structures near `max_blocks`, ensure `MAX_EP_STEPS` is large enough to finish an
  episode (roughly ≥ blocks × 10 steps for a fluent policy).
