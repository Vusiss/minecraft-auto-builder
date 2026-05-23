# reward

Reward function and terminal condition for the Minecraft auto-builder agent.

**File:** `src/reward.py`  
**Depends on:** [`item_registry`](item_registry.md), [`env_types`](env_types.md) (via TYPE_CHECKING)  
**Used by:** [`gym_wrapper`](gym_wrapper.md), [`app.py`](../app.py)

---

## Quick start

```python
from builds_dataset import MinecraftBuilds
from reward import prepare_target, compute_reward, is_terminal

db  = MinecraftBuilds()
df  = db.get_flat_world_table("charmander-statue")
tgt = prepare_target(df)

placed: set[tuple[int, int, int]] = set()
obs  = env.reset()
prev = obs
step = 0

while True:
    action = env.sample_action()
    obs, _, done, _, _ = env.step(action)

    reward, info = compute_reward(obs, prev, tgt, placed)
    done = done or is_terminal(obs, placed, tgt, max_steps=50_000, step=step)

    prev  = obs
    step += 1
```

---

## Reward constants

### Rewards

| Constant | Value | Event |
|---|---|---|
| `R_CORRECT_BLOCK` | `5.0` | Correct block placed at a target coordinate |
| `R_COMPLETION` | `50.0` | One-time bonus when every target block is placed |
| `R_PROXIMITY_MAX` | `0.10` | Maximum shaping reward for being close to the next unbuilt block |
| `R_ORIENTATION_MAX` | `0.05` | Maximum shaping reward for facing the next unbuilt block |

### Penalties

| Constant | Value | Event |
|---|---|---|
| `P_WRONG_BLOCK` | `-2.0` | Correct coordinate, wrong block type |
| `P_WASTED` | `-1.0` | Block placed outside any target coordinate |
| `P_REDUNDANT` | `-0.5` | Block placed at an already-completed coordinate |
| `P_WANDERING` | `-0.02` | Per block beyond `WANDERING_MARGIN` each step |
| `P_TIME` | `-0.005` | Every timestep (constant time penalty) |
| `P_FALL` | `-10.0` | Agent fell below `FALL_Y_THRESHOLD` |

### Thresholds

| Constant | Value | Description |
|---|---|---|
| `FALL_Y_THRESHOLD` | `-80.0` | Y below which the agent is considered to have fallen |
| `WANDERING_MARGIN` | `8.0` | Blocks outside the bbox before wandering penalty starts |
| `PROXIMITY_SCALE` | `6.0` | Distance at which proximity shaping reaches half its maximum |

---

## `StructureTarget`

```python
@dataclass(frozen=True)
class StructureTarget:
    id_map: dict[tuple[int, int, int], str]
    coords: np.ndarray
    x_min: int
    y_min: int
    z_min: int
    x_max: int
    y_max: int
    z_max: int
```

Precomputed target structure. Build once with `prepare_target(df)` and reuse across episodes.

| Field | Description |
|---|---|
| `id_map` | `(x, y, z) → "minecraft:block_id"` for every target block |
| `coords` | All target coordinates as an `(N, 3)` float32 array — for vectorised operations |
| `x_min`, `y_min`, `z_min` | Bounding box minima |
| `x_max`, `y_max`, `z_max` | Bounding box maxima |

#### Properties

| Property | Type | Description |
|---|---|---|
| `total` | `int` | Total number of target blocks (`len(id_map)`) |
| `bbox` | `tuple[int, int, int, int, int, int]` | `(x_min, y_min, z_min, x_max, y_max, z_max)` |

---

## `prepare_target`

```python
def prepare_target(df: pd.DataFrame) -> StructureTarget
```

Builds a `StructureTarget` from a flat-world DataFrame.

The DataFrame must have columns `x, y, z, mat` — the output of `MinecraftBuilds.get_flat_world_table()`.

Each `mat` value is normalised by `normalize_block_name` and converted by `name_to_id`. Rows that cannot be converted fall back to `"minecraft:stone"`.

---

## `compute_reward`

```python
def compute_reward(
    obs: Observation,
    prev_obs: Observation,
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> tuple[float, dict]
```

Computes the scalar reward and component breakdown for one transition.

| Parameter | Description |
|---|---|
| `obs` | Current observation (after action) |
| `prev_obs` | Observation from the previous step (before action) |
| `target` | Precomputed structure target |
| `placed_blocks` | Mutable set of coordinates where the correct block has been placed. **Updated in-place** |

Returns `(reward, info)` where `info` is a dict with all reward components (all floats, zero when inactive).

### Computation steps

1. **Time penalty** — always applied (`P_TIME`)
2. **Fall penalty** — when `obs.position.y < FALL_Y_THRESHOLD`
3. **Placement events** — comparing the 3×3×3 surrounding grids between `prev_obs` and `obs`:
   - new coordinate, correct type → `R_CORRECT_BLOCK`; coordinate added to `placed_blocks`
   - new coordinate, wrong type → `P_WRONG_BLOCK`
   - already completed coordinate → `P_REDUNDANT`
   - coordinate outside structure → `P_WASTED`
4. **Completion bonus** — when `len(placed_blocks) == target.total`
5. **Proximity shaping** — smoothly decays with distance to nearest unbuilt block: `PROXIMITY_SCALE / (PROXIMITY_SCALE + dist)`
6. **Orientation shaping** — cosine similarity between look direction and direction to nearest unbuilt block, clamped to `[0, 1]`
7. **Wandering penalty** — linear penalty for every block beyond `WANDERING_MARGIN` from the bbox

---

## `is_terminal`

```python
def is_terminal(
    obs: Observation,
    placed_blocks: set[Coord],
    target: StructureTarget,
    max_steps: int,
    step: int,
) -> bool
```

Returns `True` when the episode should end.

| Condition | Outcome |
|---|---|
| `len(placed_blocks) == target.total` | Success |
| `obs.position.y < FALL_Y_THRESHOLD` | Failure (fell off world) |
| `step >= max_steps` | Timeout |

---

## Internal helpers

The following functions have a `_` prefix and are internal, but some are re-used by [`gym_wrapper`](gym_wrapper.md).

### `_tk_to_id`

```python
def _tk_to_id(tk: str) -> str
```

Converts a craftground block translation key to `namespace:id` form.

| Input | Output |
|---|---|
| `"block.minecraft.red_wool"` | `"minecraft:red_wool"` |
| `"air"` | `"minecraft:air"` |
| `"minecraft:stone"` | `"minecraft:stone"` |

### `_nearest_unbuilt`

```python
def _nearest_unbuilt(
    obs: Observation,
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> tuple[Coord | None, float]
```

Vectorised nearest-unbuilt-block query. Returns `(coord, distance)` or `(None, inf)` when all blocks are placed.

### `_look_vector`

Unit vector in the direction the agent is looking. Minecraft yaw/pitch convention:  
`yaw=0` → south (+Z), `yaw=90` → west (−X), `pitch=0` → horizontal, `pitch=90` → straight down.

### `_orientation_cosine`

Cosine similarity ∈ `[−1, 1]` between the look direction and the direction to a target coordinate.

### `_detect_placements`

Compares the 3×3×3 surrounding grids of two consecutive observations. Returns `[(world_coord, block_id)]` for blocks that transitioned from air to non-air.

### `_dist_to_bbox`

Euclidean distance from the player's position to the structure bounding box (0 if inside).

### `_base_id`

Strips block-state metadata: `"minecraft:oak_stairs[facing=north]"` → `"minecraft:oak_stairs"`.
