# train.py

PPO training script for the Minecraft auto-builder agent.

**File:** `train.py`  
**Depends on:** [`src/utils`](utils.md), [`src/gym_wrapper`](gym_wrapper.md), [`src/callbacks`](callbacks.md), `stable_baselines3`

---

## Usage

```bash
python train.py                                              # default structure
python train.py charmander-statue                           # different structure
python train.py --steps 1000000                             # custom step budget
python train.py --resume models/dwarven-knife_500000_steps.zip  # continue from checkpoint
```

---

## Configuration constants

| Constant | Default | Description |
|---|---|---|
| `DEFAULT_STRUCTURE` | `"dwarven-knife"` | Structure used when none is specified on the command line |
| `TOTAL_STEPS` | `500_000` | Default training budget (overridden by `--steps`) |
| `SAVE_FREQ` | `50_000` | Checkpoint saved every this many global steps |
| `MAX_EP_STEPS` | `10_000` | Hard episode time-limit passed to `MinecraftBuildEnv` |
| `PORT` | `8025` | craftground Java server port |
| `LOG_DIR` | `Path("logs")` | TensorBoard log directory |
| `MODEL_DIR` | `Path("models")` | Checkpoint and final model directory |

### PPO hyperparameters (`PPO_KWARGS`)

| Key | Value | Description |
|---|---|---|
| `n_steps` | `2_048` | Steps collected per rollout per environment |
| `batch_size` | `64` | Mini-batch size for gradient updates |
| `n_epochs` | `10` | Gradient update passes per rollout |
| `gamma` | `0.99` | Discount factor |
| `gae_lambda` | `0.95` | GAE smoothing parameter |
| `clip_range` | `0.2` | PPO clipping threshold |
| `learning_rate` | `3e-4` | Adam learning rate |
| `ent_coef` | `0.01` | Entropy bonus coefficient (encourages exploration) |
| `vf_coef` | `0.5` | Value function loss coefficient |
| `max_grad_norm` | `0.5` | Gradient clipping threshold |

---

## `make_env`

```python
def make_env(structure: str, viewer: bool = False) -> Monitor
```

Creates a `MinecraftBuildEnv` wrapped in a SB3 `Monitor`. The monitor logs episode statistics to `LOG_DIR/<structure>/`.

---

## Training flow

1. Parse CLI arguments.
2. Create `logs/` and `models/` directories.
3. Call `clean_craftground_saves()` to remove stale world saves.
4. Build the environment with `make_env()`.
5. Load a PPO model from `--resume` path, or create a fresh one with `PPO_KWARGS`.
6. Attach `CheckpointCallback` (saves every `SAVE_FREQ` steps) and `EpisodeStatsCallback`.
7. Call `model.learn()`. Interrupt with Ctrl-C to abort and still save the model.
8. Save the final model to `models/<structure>-final.zip`.

---

## Outputs

| Path | Content |
|---|---|
| `models/<structure>_<N>_steps.zip` | Checkpoint saved every `SAVE_FREQ` steps |
| `models/<structure>-final.zip` | Final model saved after training completes or is interrupted |
| `logs/<structure>/` | TensorBoard event files |

Monitor TensorBoard during training:

```bash
tensorboard --logdir logs/
```

---

## Resuming training

```bash
python train.py dwarven-knife --resume models/dwarven-knife_500000_steps.zip
```

When resuming, `PPO.load()` restores the model weights and optimizer state. The step counter continues from where it left off (`reset_num_timesteps=False`). Hyperparameters are re-applied from `PPO_KWARGS` (except `verbose`, which is already encoded in the checkpoint).
