# run.py

Inference entry point for a trained model. Depends on [utils](utils.md),
[gym_wrapper](gym_wrapper.md), `stable_baselines3`.

## Usage

```bash
python run.py                                   # default structure, with viewer
python run.py army-truck                        # a dataset structure
python run.py my_schematic.csv                  # a custom CSV schematic
python run.py --model models/multi24-final.zip  # explicit model
python run.py --episodes 5 --no-viewer
python run.py --stochastic                      # sample actions instead of the mean
python run.py --delay 0.05                      # slow playback for watching
```

## Constants

`DEFAULT_STRUCTURE`, `MODEL_DIR`, `PORT=8025`, `MAX_EP_STEPS=20_000`, `QUICK_EP_STEPS=500`.

## `find_model(structure, explicit, quick=False)`

Returns the model path. With `--model`, uses it directly. Otherwise searches `models/` in
order: `<structure>-final.zip`, newest `<structure>_*_steps.zip`, then any `multi*-final` /
`multi*_steps` (a multi-structure model builds arbitrary structures, including ones it was
not trained on). Exits with a hint if nothing is found.

## `run_episode(...) -> (total_reward, steps, progress, skipped)`

Runs one episode, printing a live line per step (`placed/total`, `skipped`, reward) and a
final position line. Inference is deterministic by default (`--stochastic` to sample).

## Flow

Resolve structure (`resolve_structure` handles dataset name or `.csv`), find the model,
`clean_craftground_saves()`, build `MinecraftBuildEnv` (viewer on unless `--no-viewer`),
load the model, run `--episodes` episodes, print a summary. An episode is a success when
`progress >= 1.0`. Large structures may need a higher `MAX_EP_STEPS` to finish.
