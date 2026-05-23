# callbacks

Stable Baselines 3 callbacks for training the Minecraft auto-builder agent.

**File:** `src/callbacks.py`  
**Depends on:** `stable_baselines3`  
**Used by:** [`train.py`](train.md)

---

## `EpisodeStatsCallback`

```python
class EpisodeStatsCallback(BaseCallback)
```

Records per-episode metrics to TensorBoard and prints a rolling 10-episode summary to stdout. Attach to `model.learn()` alongside `CheckpointCallback`.

### Constructor

```python
EpisodeStatsCallback(verbose: int = 0)
```

### TensorBoard metrics

Logged once per completed episode under the `episode/` prefix:

| Key | Description |
|---|---|
| `episode/reward` | Total undiscounted reward for the episode |
| `episode/progress` | `placed / total` — fraction of target blocks placed |
| `episode/placed` | Absolute number of correctly placed blocks |
| `episode/steps` | Number of steps taken in the episode |

### Stdout output

Every 10 completed episodes prints a line:

```
  [ep   10]  reward_10ep= +12.34  progress_10ep= 23.5%
  [ep   20]  reward_10ep= +18.70  progress_10ep= 31.2%
```

### Internal state

| Attribute | Type | Description |
|---|---|---|
| `_ep_rewards` | `list[float]` | Total reward per completed episode |
| `_ep_placed` | `list[float]` | Progress ratio per completed episode |
| `_ep_steps` | `list[int]` | Step count per completed episode |
| `_ep_rew_buf` | `float` | Reward accumulator for the current episode |
| `_ep_step_buf` | `int` | Step counter for the current episode |

### Example

```python
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from callbacks import EpisodeStatsCallback

checkpoint_cb = CheckpointCallback(save_freq=50_000, save_path="models/", name_prefix="dwarven-knife")
stats_cb      = EpisodeStatsCallback(verbose=1)

model.learn(
    total_timesteps=500_000,
    callback=CallbackList([checkpoint_cb, stats_cb]),
)
```
