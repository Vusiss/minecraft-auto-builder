# learning_env

`src/learning_env.py` — a thin adapter over craftground. It builds the Minecraft client,
parses raw observations into [`Observation`](env_types.md), and forwards commands. All
build logic lives in [gym_wrapper](gym_wrapper.md); this layer carries no reward or
action-spec logic (an earlier reward/action-spec layer was vestigial and was removed).

Depends on [env_types](env_types.md), [inventory](inventory.md), [viewer](viewer.md).

## `MinecraftEnv`

```python
MinecraftEnv(
    inventory=None, viewer=False, port=8025,
    image_width=320, image_height=180,
    render_distance=4, simulation_distance=4, verbose=False,
)
```

The craftground server starts in the constructor (superflat, creative, peaceful, no
structure generation; flying is enabled each tick).

| Method | Behaviour |
|--------|-----------|
| `reset() -> Observation` | Reset craftground, apply the inventory, enable flying, return the first observation. |
| `add_commands(cmds)` | Queue Minecraft commands for the next step. |
| `no_op_step() -> Observation` | Step with a no-op action (flushes queued commands). |
| `step(action) -> (obs, 0.0, done, truncated, info)` | Re-enable flying, step, parse observation. Reward is always `0.0` — `gym_wrapper` computes the real reward. If the viewer window is closed, `done=True`. |
| `close()` | Shut down the viewer and craftground. Also a context manager. |

## Observation parsing

`_parse_obs` handles the craftground dict-with-`full` form and the bare-protobuf form,
falling back to a blank observation otherwise. Only `position` (x/y/z/yaw/pitch),
`velocity`, and `pov` are extracted, because those are all the wrapper consumes.
