# learning_env

Craftground wrapper exposing a clean RL interface with structured observations, configurable rewards, and action helpers.

**File:** `src/learning_env.py`  
**Depends on:** [`env_types`](env_types.md), [`inventory`](inventory.md), [`viewer`](viewer.md)

Data classes (`Position`, `Velocity`, `Observation`, `RewardSpec`, `ActionSpec`) are defined in [`env_types`](env_types.md).

---

## Quick start

```python
from env_types import RewardSpec, ActionSpec
from inventory import Inventory
from learning_env import MinecraftEnv

env = MinecraftEnv(
    inventory=Inventory(["Cobblestone", "Oak Planks", "Torch"]),
    viewer=True,
    reward_spec=RewardSpec(block_placed=2.0, step_penalty=-0.005),
    action_spec=ActionSpec(drop=False),
    port=8025,
)

obs = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)

    print(obs.position.x, obs.position.y, obs.position.z)
    print(obs.target_block)
    print(obs.is_on_ground)

    if done or truncated:
        obs = env.reset()

env.close()
```

---

## `MinecraftEnv`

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

Raw gymnasium action space from the underlying craftground environment.

#### `observation_space`

Raw gymnasium observation space from the underlying craftground environment. Separate from the structured `Observation` returned by `reset`/`step`.

---

### Methods

#### `reset`

```python
def reset(self) -> Observation
```

Resets the environment. If an `Inventory` was provided, applies it via `apply_after_reset()`. Returns the first `Observation`.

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

Available keys depend on the craftground action space:  
`forward`, `back`, `left`, `right`, `jump`, `sneak`, `sprint`, `attack`, `use`, `drop`, `camera`

#### `sample_action`

```python
def sample_action(self) -> Any
```

Returns a random action from the action space, filtered through `ActionSpec`.

#### `close`

```python
def close(self) -> None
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

All fields fall back gracefully to zero / `"air"` / empty list when absent.

---

## Built-in reward

The built-in reward is computed from `RewardSpec` on every step:

- constant step penalty (`step_penalty`)
- fall penalty when `position.y < −10` (`fall_off_world`)
- optional `custom(prev_obs, curr_obs)` function

This reward is **bypassed** when `MinecraftEnv` is used inside [`MinecraftBuildEnv`](gym_wrapper.md) — there, all reward comes from [`reward.py`](reward.md).
