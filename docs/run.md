# run.py

Evaluation script for a trained Minecraft auto-builder agent.

**File:** `run.py`  
**Depends on:** [`src/utils`](utils.md), [`src/gym_wrapper`](gym_wrapper.md), `stable_baselines3`

---

## Usage

```bash
python run.py                                                    # default structure, finds latest model
python run.py charmander-statue                                  # different structure
python run.py --model models/dwarven-knife_200000_steps.zip      # explicit model path
python run.py --episodes 5                                       # run multiple episodes
python run.py --stochastic                                       # sample actions instead of argmax
python run.py --no-viewer                                        # disable Minecraft window
```

---

## Configuration constants

| Constant | Default | Description |
|---|---|---|
| `DEFAULT_STRUCTURE` | `"dwarven-knife"` | Structure used when none is specified |
| `MODEL_DIR` | `Path("models")` | Directory searched for model files |
| `PORT` | `8025` | craftground Java server port |
| `MAX_EP_STEPS` | `10_000` | Hard episode time-limit |

---

## `find_model`

```python
def find_model(structure: str, explicit: str | None) -> Path
```

Resolves the model path to load.

- If `explicit` is given, checks that the file exists and returns it.
- Otherwise searches `MODEL_DIR` in priority order:
  1. `<structure>-final.zip` (saved after full training)
  2. Most recent `<structure>_*_steps.zip` checkpoint (by filename, descending)

Exits with an error message if no model is found.

---

## `run_episode`

```python
def run_episode(
    model: PPO,
    env: MinecraftBuildEnv,
    episode: int,
    deterministic: bool = True,
) -> tuple[float, int, float]
```

Runs one complete episode and returns `(total_reward, steps, progress)`.

Prints a live progress line to stdout on every step:

```
  ep 1  step   142  placed 3/47  reward   +14.82
```

| Return value | Description |
|---|---|
| `total_reward` | Sum of all step rewards |
| `steps` | Number of steps taken |
| `progress` | `placed / total` at episode end |

---

## Evaluation flow

1. Resolve the model path with `find_model()`.
2. Call `clean_craftground_saves()`.
3. Load the structure inventory and target with `load_structure()`.
4. Create `MinecraftBuildEnv` with `viewer=True` (unless `--no-viewer`).
5. Load the PPO model with `PPO.load()`.
6. Run `--episodes` episodes, collecting reward, steps, and progress.
7. Print a summary table. Ctrl-C stops the loop early and still prints results for completed episodes.

---

## Output summary

After all episodes complete:

```
────────────────────────────
  Episodes   : 5
  Avg reward : +38.21
  Avg steps  : 4312
  Avg progr. : 67.3%
  Successes  : 2/5
```

An episode counts as a **success** when `progress >= 1.0` (all target blocks placed).
