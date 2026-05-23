# Minecraft Auto-Builder — project overview

An RL agent (PPO) that learns to place Minecraft blocks to match a given target structure.

---

## How it works

1. **Dataset** — structures are downloaded from HuggingFace (grabcraft.com, Parquet format). Each structure is a list of blocks `(x, y, z, mat)`.
2. **Environment** — craftground runs Minecraft as a Java server and exposes a gRPC API. The agent observes the world through a camera and a 3×3×3 block grid around itself, and executes actions (movement, camera, block placement).
3. **Reward** — shaped signal: the agent earns points for each correctly placed block, a small bonus for being close to the next target, and penalties for wasting blocks, wandering, and falling.
4. **Training** — PPO (Stable Baselines 3) with a 42-dimensional observation vector and a 10-dimensional discrete action space.

---

## Module map

```
src/
├── env_types.py       # data classes (Position, Velocity, Observation, RewardSpec, ActionSpec)
├── builds_dataset.py  # access to the HuggingFace dataset
├── item_registry.py   # block name → Minecraft ID mapping
├── inventory.py       # player inventory construction
├── learning_env.py    # craftground wrapper with structured observations
├── reward.py          # reward function + StructureTarget
├── gym_wrapper.py     # Gymnasium environment for PPO
├── viewer.py          # pygame POV preview window
├── callbacks.py       # SB3 EpisodeStatsCallback
└── utils.py           # session helpers (load_structure, clean_craftground_saves)

train.py               # PPO training
run.py                 # trained model evaluation
```

---

## Data flow

```
utils.py  load_structure(structure)
  │
  ├─► builds_dataset.py   get_dimensions, get_block_counts, get_flat_world_table
  │        │
  │        └─► item_registry.py   normalize_block_name + name_to_id
  │
  ├─► inventory.py        Inventory, ItemStack
  │
  └─► reward.py           prepare_target(df) → StructureTarget
                                 │
                                 └─► gym_wrapper.py   MinecraftBuildEnv
                                        │  uses target for:
                                        │  ─ _encode  (obs → vector)
                                        │  ─ compute_reward
                                        │  ─ is_terminal
                                        │
                                        └─► learning_env.py  MinecraftEnv
                                               │
                                               ├─► inventory.py
                                               └─► viewer.py
```

---

## Module dependencies

| Module | Imports |
|---|---|
| `env_types` | `numpy` |
| `item_registry` | `re` |
| `builds_dataset` | `pandas`, `urllib` |
| `inventory` | `item_registry` |
| `viewer` | `pygame`, `numpy` |
| `learning_env` | `env_types`, `inventory`, `viewer`, `craftground` |
| `reward` | `env_types` (TYPE_CHECKING), `item_registry`, `numpy` |
| `gym_wrapper` | `learning_env`, `reward`, `gymnasium`, `numpy` |
| `utils` | `builds_dataset`, `inventory`, `item_registry`, `reward` |
| `callbacks` | `stable_baselines3` |

---

## Entry-point scripts

### `train.py` — PPO training

```bash
python train.py                          # default structure
python train.py charmander-statue
python train.py --steps 1000000
python train.py --resume models/dwarven-knife_500000_steps.zip
```

Checkpoints are saved every `SAVE_FREQ` steps in `models/`. TensorBoard logs go to `logs/`.

```bash
tensorboard --logdir logs/
```

### `run.py` — evaluation

```bash
python run.py                                        # default structure
python run.py charmander-statue
python run.py --model models/dwarven-knife_200000_steps.zip
python run.py --episodes 5
python run.py --stochastic                           # sample instead of argmax
python run.py --no-viewer                            # disable Minecraft window
```

---

## Documentation index

| Module | Documentation |
|---|---|
| `env_types` | [env_types.md](env_types.md) |
| `builds_dataset` | [builds_dataset.md](builds_dataset.md) |
| `item_registry` | [item_registry.md](item_registry.md) |
| `inventory` | [inventory.md](inventory.md) |
| `learning_env` | [learning_env.md](learning_env.md) |
| `reward` | [reward.md](reward.md) |
| `gym_wrapper` | [gym_wrapper.md](gym_wrapper.md) |
| `viewer` | [viewer.md](viewer.md) |
| `utils` | [utils.md](utils.md) |
| `callbacks` | [callbacks.md](callbacks.md) |
| `train.py` | [train.md](train.md) |
| `run.py` | [run.md](run.md) |
