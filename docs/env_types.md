# env_types

Shared data classes used across the environment, reward, and training modules.

**File:** `src/env_types.py`  
**Used by:** [`learning_env`](learning_env.md), [`reward`](reward.md), [`gym_wrapper`](gym_wrapper.md)

---

## `Position`

```python
@dataclass
class Position:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
```

Player location and camera orientation in world space.

| Field | Description |
|---|---|
| `x`, `y`, `z` | World coordinates |
| `yaw` | Horizontal look angle in degrees. `0` = south (+Z), `90` = west (−X), `±180` = north (−Z), `−90` = east (+X) |
| `pitch` | Vertical look angle in degrees. `0` = horizontal, `90` = straight down |

---

## `Velocity`

```python
@dataclass
class Velocity:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
```

Player velocity vector in world units per tick. A large negative `y` indicates free-fall.

---

## `Observation`

```python
@dataclass
class Observation:
    position: Position
    surrounding_blocks: np.ndarray
    target_block: str | None
    target_block_pos: tuple[int, int, int] | None
    inventory: list[dict]
    held_item: str | None
    height_info: dict
    is_on_ground: bool
    velocity: Velocity
    block_collisions: list[str]
    pov: np.ndarray
```

All information available at each environment step.

| Field | Type | Description |
|---|---|---|
| `position` | `Position` | Player location and look direction |
| `surrounding_blocks` | `np.ndarray` shape `(3, 3, 3)` | Block names in a 3×3×3 grid centred on the player. Indexed `[dx, dy, dz]` with offset −1..+1 mapped to 0..2. Each cell is a block name string (e.g. `"minecraft:stone"`) or `"air"` |
| `target_block` | `str \| None` | Translation key of the block in the player's crosshair (raycast result), or `None` |
| `target_block_pos` | `tuple \| None` | World coordinates `(x, y, z)` of `target_block`, or `None` |
| `inventory` | `list[dict]` | Non-empty slots as `{"slot": int, "id": str, "count": int}` |
| `held_item` | `str \| None` | Item ID in hotbar slot 0, or `None` if empty |
| `height_info` | `dict` | `{"floor_y": int}` — nearest solid block below the player |
| `is_on_ground` | `bool` | `True` when the player is standing on a solid surface |
| `velocity` | `Velocity` | Current velocity vector |
| `block_collisions` | `list[str]` | Block names the player is currently intersecting |
| `pov` | `np.ndarray` shape `(H, W, 3)` `uint8` | RGB camera frame |

---

## `RewardSpec`

```python
@dataclass
class RewardSpec:
    block_placed: float = 1.0
    block_broken: float = 0.0
    step_penalty: float = -0.01
    fall_off_world: float = -10.0
    custom: Callable[[Observation, Observation], float] | None = None
```

Reward configuration for [`MinecraftEnv`](learning_env.md)'s built-in reward signal. Not used by [`MinecraftBuildEnv`](gym_wrapper.md), which delegates all reward computation to [`reward.py`](reward.md).

| Field | Default | Description |
|---|---|---|
| `block_placed` | `1.0` | Added each time a block is placed |
| `block_broken` | `0.0` | Added each time a block is broken |
| `step_penalty` | `-0.01` | Added every step |
| `fall_off_world` | `-10.0` | Added when `position.y < −10` |
| `custom` | `None` | Optional `(prev_obs, curr_obs) → float` added on top |

---

## `ActionSpec`

```python
@dataclass
class ActionSpec:
    movement: bool = True
    camera: bool = True
    attack: bool = True
    use: bool = True
    hotbar: bool = True
    drop: bool = False
    inventory: bool = False
```

Controls which action dimensions [`MinecraftEnv`](learning_env.md) exposes. Disabled dimensions are zeroed out before forwarding to craftground.

| Field | Default | Controls |
|---|---|---|
| `movement` | `True` | `forward`, `back`, `left`, `right`, `jump`, `sneak`, `sprint` |
| `camera` | `True` | `camera_pitch`, `camera_yaw` |
| `attack` | `True` | Left-click (break blocks) |
| `use` | `True` | Right-click (place blocks / interact) |
| `hotbar` | `True` | Hotbar slot selection 0–8 |
| `drop` | `False` | Drop held item |
| `inventory` | `False` | Open/close inventory screen |
