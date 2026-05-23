# gym_wrapper

Gymnasium-compatible environment wrapping [`MinecraftEnv`](learning_env.md) for RL training with PPO.

**File:** `src/gym_wrapper.py`  
**Depends on:** [`learning_env`](learning_env.md), [`reward`](reward.md)

---

## Overview

`MinecraftBuildEnv` runs one episode = the agent tries to place all blocks of the target structure. It converts raw craftground observations into a fixed-size float32 vector and decodes the agent's discrete actions into the format expected by craftground V2.

---

## Constants

| Constant | Value | Description |
|---|---|---|
| `CAMERA_DELTAS` | `[-30, -15, -5, -2, 0, 2, 5, 15, 30]` degrees | Available camera angle deltas per step |
| `N_CAM` | `9` | Number of discrete camera options |
| `POS_SCALE` | `32.0` | Position normalisation scale (world units) |
| `DIST_SCALE` | `32.0` | Distance normalisation scale |
| `OBS_DIM` | `42` | Observation vector dimension |

---

## `MinecraftBuildEnv`

```python
class MinecraftBuildEnv(gym.Env)
```

### Constructor

```python
MinecraftBuildEnv(
    structure_name: str,
    target: StructureTarget,
    inventory: Inventory,
    max_steps: int = 10_000,
    port: int = 8025,
    viewer: bool = False,
    render_mode: str | None = None,
)
```

| Parameter | Default | Description |
|---|---|---|
| `structure_name` | — | Human-readable name used for logging only |
| `target` | — | Precomputed structure target from `reward.prepare_target(df)` |
| `inventory` | — | [`Inventory`](inventory.md) applied after every reset |
| `max_steps` | `10_000` | Hard episode time-limit |
| `port` | `8025` | craftground server port |
| `viewer` | `False` | Show the Minecraft window (useful for evaluation, not training) |
| `render_mode` | `None` | `"rgb_array"` returns the last frame from `render()` |

craftground starts lazily on the first `reset()` call.

---

### Action space

`MultiDiscrete([2, 2, 2, 2, 2, 2, 2, 2, 9, 9])` — 10 dimensions:

| Index | Action | Values |
|---|---|---|
| `0` | `forward` | 0/1 |
| `1` | `back` | 0/1 |
| `2` | `left` | 0/1 |
| `3` | `right` | 0/1 |
| `4` | `jump` | 0/1 |
| `5` | `sneak` | 0/1 |
| `6` | `sprint` | 0/1 |
| `7` | `use` (place block) | 0/1 |
| `8` | camera pitch delta index | 0–8 → `CAMERA_DELTAS` |
| `9` | camera yaw delta index | 0–8 → `CAMERA_DELTAS` |

Attack, drop, inventory, and hotbar are disabled — the agent cannot break blocks or switch slots.

---

### Observation space

`Box(float32, shape=(42,))` — 42-dimensional vector:

| Indices | Content | Normalisation |
|---|---|---|
| `[0:3]` | Position relative to structure bbox centre `(dx, dy, dz)` | ÷ `POS_SCALE` |
| `[3:5]` | Look direction `(yaw, pitch)` | ÷ 180°, ÷ 90° |
| `[5:8]` | Velocity `(vx, vy, vz)` | none |
| `[8]` | `is_on_ground` | 0.0 / 1.0 |
| `[9]` | `floor_y` | ÷ `POS_SCALE` |
| `[10:37]` | 27 blocks from the 3×3×3 surrounding grid | vocab index ÷ `vocab_size` |
| `[37:40]` | Unit vector toward the nearest unbuilt block | L2-normalised |
| `[40]` | Distance to the nearest unbuilt block | ÷ `DIST_SCALE` |
| `[41]` | Completion ratio `placed / total` | 0.0–1.0 |

The block vocabulary (`_vocab`) is built from the unique block IDs in `target.id_map`. Unknown blocks map to `_unknown_idx`.

---

### Gym methods

#### `reset`

```python
def reset(*, seed=None, options=None) -> tuple[np.ndarray, dict]
```

Resets episode state (`_placed_blocks`, `_step_count`). Starts craftground on first call. Returns encoded observation vector and empty info dict.

#### `step`

```python
def step(action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]
```

Executes one action. The returned `info` dict contains:

| Key | Type | Description |
|---|---|---|
| `placed` | `int` | Number of correctly placed blocks |
| `total` | `int` | Total blocks in the structure |
| `progress` | `float` | `placed / total` |
| `correct_block` | `float` | Reward component |
| `completion` | `float` | Reward component |
| `proximity` | `float` | Reward component |
| `orientation` | `float` | Reward component |
| `wrong_block` | `float` | Reward component |
| `wasted` | `float` | Reward component |
| `redundant` | `float` | Reward component |
| `wandering` | `float` | Reward component |
| `time` | `float` | Reward component |
| `fall` | `float` | Reward component |

The episode terminates when: all blocks are placed, the agent falls below `FALL_Y_THRESHOLD`, or `max_steps` is exceeded.

#### `render`

```python
def render(self) -> np.ndarray | None
```

Returns the last POV frame (H×W×3 uint8) when `render_mode="rgb_array"`. Otherwise `None`.

#### `close`

```python
def close(self) -> None
```

Shuts down the craftground server. Safe to call multiple times.

---

### Example — training with PPO

```python
from app import load_structure
from gym_wrapper import MinecraftBuildEnv
from stable_baselines3 import PPO

inv, tgt = load_structure("dwarven-knife")
env = MinecraftBuildEnv(
    structure_name="dwarven-knife",
    target=tgt,
    inventory=inv,
    max_steps=10_000,
)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=500_000)
model.save("models/dwarven-knife-final")

env.close()
```
