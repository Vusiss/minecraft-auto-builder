# callbacks

`src/callbacks.py` — Stable-Baselines3 callbacks used by [train.py](train.md).

## `VecNormalizeCheckpointCallback(save_freq, save_path, verbose=0)`

Saves the `VecNormalize` running statistics to `save_path` every `save_freq` steps, so a
checkpoint can be resumed with matching normalization.

## `EpisodeStatsCallback(verbose=0)`

Aggregates per-episode metrics across **all** vectorized environments and logs them with
`logger.record_mean` (a mean over the dump window, not a single-env point sample). Prints a
rolling 10-episode summary to stdout.

TensorBoard keys: `episode/reward`, `episode/progress`, `episode/placed`, `episode/steps`,
`episode/aim_on_target`, and `progress_by_structure/<name>` (per-structure progress, which
shows whether a multi-structure policy generalizes or only learns the easy builds).
