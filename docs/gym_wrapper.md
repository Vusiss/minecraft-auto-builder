# gym_wrapper

`src/gym_wrapper.py` — the Gymnasium environment used for PPO. See
[overview](overview.md) for the full design rationale (auto-build, potential shaping,
flight band, stuck recovery, support search); this file documents the API.

Depends on [learning_env](learning_env.md) and [reward](reward.md).

## `MinecraftBuildEnv(gym.Env)`

```python
MinecraftBuildEnv(
    structure_name=None, target=None, inventory=None,
    max_steps=10_000, port=8025, viewer=False, render_mode=None,
    structures=None,
)
```

Provide either a single `(structure_name, target)` or `structures=[(name, target), ...]`
for multi-structure training (one structure sampled per episode). `inventory` is applied
on every reset. The constructor rejects any structure whose `fill` volume exceeds
`FILL_CMD_LIMIT`. craftground starts lazily on the first `reset()`.

- Action space: `Box(-1, 1, shape=(3,))` — forward/back, strafe, pitch delta.
- Observation space: `Box(shape=(15,))` — see [overview](overview.md#observation--15-floats).

### `reset(seed=None, options=None) -> (obs, {})`

Samples the episode's structure, computes the build order, resets stuck/queue state,
chooses a spawn point on a ring of radius `[SPAWN_MIN_R, SPAWN_MAX_R]`, pre-aims yaw/pitch
at the first target, rebuilds the world (`_world_reset_commands`), and teleports the agent
into the flight band. Two no-op ticks ensure the first observation is post-teleport.

### `step(action) -> (obs, reward, terminated, truncated, info)`

Decodes the action, advances craftground, computes shaping + auto-build, runs stuck
recovery, clamps altitude, and checks completion / flew-away. `info` keys: `placed`,
`total`, `progress`, `skipped`, `aim_on_target`, `structure`, plus per-event components
(`shaping`, `build`, `completion`, `flew_away`, `requeue`/`skip`, `stuck`).

### `render()` / `close()`

`render()` returns the last POV frame when `render_mode="rgb_array"`. `close()` shuts down
craftground.

## Key constants

`DMAX=6` (build range), `BUILD_AIM_TOL_DEG=22`, `DMIN=1.5`, `CAM_MAX_DEG=6`,
`MOVE_DEADZONE=0.3`, `ALT_FLOOR_MARGIN=1`/`ALT_CEIL_MARGIN=3` (flight band),
`STUCK_BUDGET=120`/`MAX_RETRIES=2` (recovery), `R_BUILD=10`, `R_COMPLETION=50`,
`R_APPROACH=0.6`, `PHI_AIM=0.75`, `P_TIME=-0.005`, `P_FLEW_AWAY=-20`, `P_STUCK=-1`,
`SPAWN_MIN_R=4`/`SPAWN_MAX_R=8`.

## Internal methods

`_aim_geometry` (distance, angle errors, `aim_ready`, approach potential),
`_phi` (state potential for shaping), `_build_obs` (observation vector),
`_support_of` (orthogonal-then-diagonal neighbour search), `_recover_from_stuck`
(requeue/drop), `_band_anchor_y` / `_clamp_altitude` (flight band), `_decode`
(action → craftground dict), `_world_reset_commands` (per-episode world reset; pure and
unit-tested without Minecraft).
