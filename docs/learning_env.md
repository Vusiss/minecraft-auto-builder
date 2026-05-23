# learning_env

Craftground wrapper exposing a clean RL interface with structured observations, configurable rewards, and action helpers.

**File:** `src/learning_env.py`  
**Depends on:** [`inventory`](inventory.md), [`viewer`](viewer.md)

---

## Intended usage — `app.py`

```python
from inventory import Inventory, ItemStack, Slot
from learning_env import MinecraftEnv, RewardSpec, ActionSpec

env = MinecraftEnv(
    inventory=Inventory(["Cobblestone", "Oak Planks", "Torch"]),
    viewer=True,
    reward_spec=RewardSpec(block_placed=2.0, step_penalty=-0.005),
    action_spec=ActionSpec(drop=False),
    port=8025,
)

obs = env.reset()

for _ in range(1000):
    action = env.action_space.sample()           # or your policy
    obs, reward, done, truncated, info = env.step(action)

    print(obs.position.x, obs.position.y, obs.position.z)
    print(obs.target_block)
    print(obs.is_on_ground)

    if done or truncated:
        obs = env.reset()

env.close()
```

---

## Data classes

### `Position`

```python
@dataclass
class Position:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0    # horizontal look angle in degrees
    pitch: float = 0.0  # vertical look angle in degrees
```

Player location and camera orientation in world space.

---

### `Velocity`

```python
@dataclass
class Velocity:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
```

Player velocity vector. A large negative `y` indicates free-fall; values near zero with `is_on_ground=False` may indicate being stuck.

---

### `Observation`

```python
@dataclass
class Observation:
    position:           Position
    surrounding_blocks: np.ndarray    # (3, 3, 3) block names / IDs
    target_block:       str | None
    inventory:          list[dict]
    height_info:        dict
    is_on_ground:       bool
    velocity:           Velocity
    block_collisions:   list[str]
    pov:                np.ndarray    # (H, W, 3) uint8 RGB
```

All information available at each step, grouped by purpose:

| Purpose | Field(s) |
|---|---|
| Where am I? | `position.x/y/z`, `position.yaw/pitch` |
| What's around me? | `surrounding_blocks` — 3×3×3 grid centred on the player |
| What am I aiming at? | `target_block` — block name from raycast, `None` if nothing in range |
| What can I place? | `inventory` — list of `{"slot", "id", "count"}` dicts |
| What's the terrain like? | `height_info["floor_y"]`, `height_info["height_above_ground"]` |
| Am I stuck / colliding? | `block_collisions`, `is_on_ground`, `velocity` |
| Visual input | `pov` — current camera frame as a numpy RGB image |

**`surrounding_blocks`** is indexed `[dx, dy, dz]` where `(0, 0, 0)` is the player's feet. Each cell contains the block name string (e.g. `"minecraft:stone"`) or `"air"` when the field is not provided by the environment.

**`inventory`** mirrors the craftground inventory format:
```python
[{"slot": 0, "id": "minecraft:cobblestone", "count": 64}, ...]
```

---

## `RewardSpec`

```python
@dataclass
class RewardSpec:
    block_placed:   float = 1.0
    block_broken:   float = 0.0
    step_penalty:   float = -0.01
    fall_off_world: float = -10.0
    custom: Callable[[Observation, Observation], float] | None = None
```

Defines what earns reward and what incurs a penalty.

| Field | Default | Description |
|---|---|---|
| `block_placed` | `1.0` | Reward added when a block is placed (tracked via custom hook) |
| `block_broken` | `0.0` | Reward added when a block is broken |
| `step_penalty` | `-0.01` | Added every step — encourages efficiency |
| `fall_off_world` | `-10.0` | Added when `position.y < -10` |
| `custom` | `None` | Optional function `(prev_obs, curr_obs) -> float` added on top of the built-in signals |

**Custom reward example — reward for moving upward:**

```python
def height_reward(prev: Observation, curr: Observation) -> float:
    return max(0.0, curr.position.y - prev.position.y) * 0.5

env = MinecraftEnv(
    reward_spec=RewardSpec(custom=height_reward),
)
```

---

## `ActionSpec`

```python
@dataclass
class ActionSpec:
    movement: bool = True   # forward / back / left / right / jump / sneak / sprint
    camera:   bool = True   # yaw and pitch delta
    attack:   bool = True   # break blocks (left-click)
    use:      bool = True   # place blocks / interact (right-click)
    hotbar:   bool = True   # select hotbar slot 0–8
    drop:     bool = False  # drop held item
```

Controls which action dimensions are available. Disabling unused dimensions reduces the action space size, which can help training.

---

## `MinecraftEnv`

```python
class MinecraftEnv
```

Main environment class. Wraps a craftground instance with structured observations, reward computation, and an optional live preview window.

### Constructor

```python
MinecraftEnv(
    inventory:           Inventory | None = None,
    viewer:              bool = False,
    reward_spec:         RewardSpec | None = None,
    action_spec:         ActionSpec | None = None,
    port:                int = 8025,
    image_width:         int = 320,
    image_height:        int = 180,
    render_distance:     int = 4,
    simulation_distance: int = 4,
    verbose:             bool = False,
)
```

| Parameter | Default | Description |
|---|---|---|
| `inventory` | `None` | [`Inventory`](inventory.md) applied on every `reset()`; `None` = default empty inventory |
| `viewer` | `False` | Open a live pygame window showing the agent's POV |
| `reward_spec` | `None` | Reward configuration; defaults to `RewardSpec()` |
| `action_spec` | `None` | Action space configuration; defaults to `ActionSpec()` |
| `port` | `8025` | Port for the craftground Java server |
| `image_width` | `320` | Camera resolution width |
| `image_height` | `180` | Camera resolution height |
| `render_distance` | `4` | Minecraft render distance in chunks |
| `simulation_distance` | `4` | Minecraft simulation distance in chunks |
| `verbose` | `False` | Print craftground server output |

The craftground server starts immediately in the constructor.

---

### Properties

#### `action_space`

Raw gymnasium action space from the underlying craftground environment. Pass samples from this to `step()`.

#### `observation_space`

Raw gymnasium observation space from the underlying craftground environment (the structured `Observation` returned by `reset`/`step` is separate from this).

---

### Methods

#### `reset`

```python
def reset(self) -> Observation
```

Resets the environment. If an `Inventory` was provided, applies it via `reset_options()`. Returns the first `Observation`.

#### `step`

```python
def step(self, action) -> tuple[Observation, float, bool, bool, dict]
```

Advances the environment by one tick. Returns `(obs, reward, done, truncated, info)`.

If `viewer=True`, renders the current POV frame. Closing the viewer window sets `done=True`.

#### `no_op`

```python
def no_op(self) -> Any
```

Returns a valid no-op action compatible with the current action space version (V1 or V2). Useful as a base for `make_action`.

#### `make_action`

```python
def make_action(**kwargs) -> Any
```

Builds an action from a no-op base, overriding only the named keys.

```python
action = env.make_action(forward=1, jump=1)
obs, reward, done, truncated, info = env.step(action)
```

Available keys depend on the craftground action space, typically:
`forward`, `back`, `left`, `right`, `jump`, `sneak`, `sprint`, `attack`, `use`, `drop`, `camera`

#### `close`

```python
def close() -> None
```

Shuts down the viewer (if open) and the craftground server. Safe to call multiple times.

---

### Context manager

```python
with MinecraftEnv(inventory=inv, viewer=True) as env:
    obs = env.reset()
    ...
```

`close()` is called automatically on exit.

---

## Observation parsing

`MinecraftEnv` handles both observation formats returned by craftground:

- **Dict** (`isinstance(obs, dict)`) — modern V2 API
- **Protobuf** (`hasattr(obs, "DESCRIPTOR")`) — older API

All fields fall back gracefully to zero / `"air"` / empty list when a field is absent, so the environment works even with partial observation configurations.
