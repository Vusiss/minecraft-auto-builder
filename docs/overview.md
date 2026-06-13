# Minecraft Auto-Builder — Overview

A reinforcement-learning agent that flies above a target structure and rebuilds it
block by block. Training uses PPO (Stable-Baselines3) over a Gymnasium environment
wrapped around [craftground](https://github.com/yhs0602/CraftGround) (a real Minecraft
client driven over gRPC). Target structures come from the
`mattismegevand/minecraft_builds` dataset, or from any user-supplied CSV schematic.

This file is the architecture reference and holds the design rationale. The code itself
carries no comments — the "why" lives here and in the per-module docs.

## Pipeline

```
dataset / CSV ──> utils.resolve_structure ──> (Inventory, StructureTarget)
                                                  │
                          train.py / run.py ──> MinecraftBuildEnv (Gymnasium)
                                                  │  wraps
                                                  └─> MinecraftEnv ──> craftground (Minecraft)
```

| File | Role |
|------|------|
| `train.py` | Build a structure pool, wrap `N_ENVS` envs in `VecNormalize`, train PPO, checkpoint + log. |
| `run.py` | Load a trained model and run inference on one structure (optional viewer). |
| `src/gym_wrapper.py` | The Gymnasium environment: observation, reward, action, build logic. |
| `src/learning_env.py` | Thin adapter over craftground: builds the client, parses observations, sends commands. |
| `src/reward.py` | `StructureTarget`, build-order computation, distance helper. |
| `src/utils.py` | Structure/inventory loading, pool selection, environment cleanup. |
| `src/builds_dataset.py` | Dataset download and query. |
| `src/inventory.py`, `src/item_registry.py` | Inventory construction and block-name → id mapping. |
| `src/env_types.py` | `Position`, `Velocity`, `Observation` dataclasses. |
| `src/viewer.py` | Optional pygame window for inference. |
| `src/callbacks.py` | TensorBoard episode statistics + VecNormalize checkpointing. |

Per-module docs: [gym_wrapper](gym_wrapper.md), [learning_env](learning_env.md),
[reward](reward.md), [utils](utils.md), [builds_dataset](builds_dataset.md),
[inventory](inventory.md), [item_registry](item_registry.md), [env_types](env_types.md),
[viewer](viewer.md), [callbacks](callbacks.md), [train](train.md), [run](run.md).

## Task formulation

The agent rebuilds one block at a time, in a fixed bottom-up order
(`reward.compute_build_order`): every block has a placed neighbour to attach to before it
is targeted. Placement is **synthetic** — when the geometry is right, the environment
issues a `setblock` command. There is no learned "place" action.

### Action space — `Box(3,)`, range `[-1, 1]`

| index | meaning |
|-------|---------|
| 0 | forward / back (thresholded at ±`MOVE_DEADZONE`) |
| 1 | strafe right / left |
| 2 | camera pitch delta (× `CAM_MAX_DEG` per step) |

Yaw is locked (set once at spawn, facing the target); vertical motion is not an action
(altitude comes from the flight band). Navigation is body-frame strafing while the camera
only pitches down, which keeps navigation independent of the yaw singularity directly
above the target.

### Observation — 15 floats

`[0] sin(yaw_err)`, `[1] cos(yaw_err)` (yaw error damped near the target),
`[2] pitch_err/90`, `[3] to_fwd`, `[4] to_side` (body-frame direction to target),
`[5] dist/16`, `[6] dy/16`, `[7] aim_ready`, `[8] in_range`, `[9] too_close`,
`[10] v_fwd`, `[11] v_side`, `[12] progress`, `[13] hor_dist/16`,
`[14] stuck_frac` (steps on current target / `STUCK_BUDGET`).

### Auto-build

When `aim_ready` holds (angle error < `BUILD_AIM_TOL_DEG` and distance ≤ `DMAX`), the
block is placed and the target advances — no learned trigger. An earlier design used a
learned "build" action with penalties for pressing it without aim; PPO drove that
action's Gaussian mean far negative within the first updates, after which it effectively
never fired and `R_BUILD` became unreachable (the entropy bonus does not act on the mean,
so there was no recovery force). Since placement is synthetic, the trigger modelled
nothing real and was removed.

### Reward

```
step:        P_TIME (-0.005) every step
shaping:     phi(s') - phi(s),  phi = R_APPROACH*phi_app + PHI_AIM*(1 - ang_err/180)
build:       +R_BUILD (10) per placed block
completion:  +R_COMPLETION (50) when the whole queue is processed
flew away:   P_FLEW_AWAY (-20)
stuck:       P_STUCK (-1) when a target is requeued/dropped
```

Shaping is a single **potential** applied as a difference, with the baseline reset on
target change. A potential difference keeps the optimal policy unchanged (cycles net to
zero, so aim cannot be farmed). An earlier version used an *absolute* per-step angle
penalty; because angle error shrinks as the agent backs away at low pitch, that made
retreating profitable. Folding approach and aim into one state potential removes the
exploit and makes approaching value-positive.

### Flight band (altitude)

The agent is hard-clamped (`tp`) into `[anchor+1, anchor+3]`, where the anchor is the
**layer of the current target block** (`_band_anchor_y`), not the structure top. Building
is bottom-up, so the space above the current layer is always empty and the band climbs
with construction. Eye-to-target distance stays ~2–4 m regardless of structure height, so
arbitrarily tall builds remain reachable. (Anchoring the band at the structure top put the
lower layers of anything taller than ~2–3 layers outside `DMAX`.)

The `flew_away` guard is measured against the structure top (`y_max`), not the anchor:
when the build order steps down to a lower layer the anchor drops before the clamp pulls
the agent down, and a guard tied to the anchor would punish a correct placement.

### Stuck detection and recovery

`_steps_on_target` counts steps without a placement; after `STUCK_BUDGET`,
`_recover_from_stuck` moves the target to the back of the queue (up to `MAX_RETRIES`
times — usually easier once neighbours exist) and then drops it. The target index always
advances, so the next step faces a different target (a different observation) and a
deterministic policy escapes a limit cycle. `obs[14] = stuck_frac` exposes the stagnation
so the policy can also learn to recover. The build never hangs indefinitely on one block.
Completion is `target_idx >= len(build_order)`; `placed`/`progress` count only blocks set.

### Support and aim point

`_support_of` searches the 6 orthogonal neighbours first (a wall gives the cleanest aim
point), then the 20 diagonal ones; a floating block (no occupied neighbour) is aimed at
its centre from above. `aim_ready` does not require a support — the aim point is always
defined, so every target is placeable. Restricting support to orthogonal neighbours
previously made diagonally-connected blocks (tree foliage, organic shapes) permanently
unplaceable, freezing the whole build (a pink-tree schematic stalled at 70%).

## Multi-structure training and generalization

`MinecraftBuildEnv(structures=[(name, target), ...])` samples one structure per episode,
so the policy learns relations to the *target* rather than memorizing one build. On a
switch, `_world_reset_commands` clears the previous structure's bounding box (air + grass
on the scaffold row) before laying the new scaffold and clearing the new build area. All
structures share a world origin (`get_flat_world_table` normalizes to x,z ≥ 0, y = base_y).

`utils.select_structure_pool` deterministically (by `seed`) picks structures small enough
to build in one episode and prepare with a single `fill`, and with at most
`max_block_types=9` distinct block types after normalization, so the palette fits in the
hotbar (slots 0–8).

## Custom schematics

`run.py <path.csv>` / `train.py <path.csv>` accept a CSV with columns `x,y,z,mat`
(`mat` = a block name like `minecraft:stone` or `Stone`). `resolve_structure` routes a
`.csv` path to `load_structure_from_file` and a plain name to the dataset. A
multi-structure model (`models/multi<N>-*`) builds arbitrary schematics, including unseen ones.

## Configuration knobs

- Episode length: `train.MAX_EP_STEPS`, `run.MAX_EP_STEPS`. Large structures need a higher
  cap (roughly ≥ blocks × 10 steps for a fluent policy).
- Pool: `train.POOL_SIZE`, or pass explicit names/paths; `select_structure_pool` filters.
- Flight band / build range: `ALT_FLOOR_MARGIN`, `ALT_CEIL_MARGIN`, `DMAX`,
  `BUILD_AIM_TOL_DEG` in `gym_wrapper.py`.
- `VecNormalize` uses `norm_reward=False`: the reward scale is hand-designed, and
  normalizing it amplified penalties early in training when return variance is tiny.

## Usage

```bash
python train.py                       # automatic pool of POOL_SIZE structures
python train.py army-truck small-cat-statue
python train.py my_schematic.csv
python train.py --quick               # short debug run
tensorboard --logdir logs/

python run.py                         # default structure, with viewer
python run.py my_schematic.csv --no-viewer --episodes 3
```
