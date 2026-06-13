# env_types

`src/env_types.py` — dataclasses shared by [learning_env](learning_env.md) and
[gym_wrapper](gym_wrapper.md). Trimmed to exactly what the wrapper consumes.

## `Position`

```python
@dataclass
class Position:
    x = y = z = yaw = pitch = 0.0
```

World coordinates and camera orientation. Minecraft convention: `yaw=0` faces south (+Z),
`yaw=90` faces west (−X); `pitch=0` is horizontal, `pitch=90` is straight down.

## `Velocity`

```python
@dataclass
class Velocity:
    x = y = z = 0.0
```

World-units-per-tick velocity.

## `Observation`

```python
@dataclass
class Observation:
    position: Position
    velocity: Velocity
    pov: np.ndarray   # (H, W, 3) uint8 camera frame
```

The only fields the wrapper uses. `learning_env._parse_obs` fills them from craftground;
everything else craftground can report (raycast, surrounding blocks, inventory, …) is not
requested or parsed.
