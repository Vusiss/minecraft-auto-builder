# reward

`src/reward.py` — the target representation and build-order computation. The runtime
reward itself lives in [gym_wrapper](gym_wrapper.md) (potential shaping + auto-build); the
old standalone reward function was removed. Used by [gym_wrapper](gym_wrapper.md) and
[utils](utils.md).

## `StructureTarget`

```python
@dataclass(frozen=True)
class StructureTarget:
    id_map: dict[(int,int,int), str]      # coordinate -> "minecraft:block_id"
    x_min, y_min, z_min: int              # bounding box minima
    x_max, y_max, z_max: int              # bounding box maxima
    total: int                            # property: len(id_map)
```

Build once with `prepare_target(df)` and reuse across episodes.

## `prepare_target(df) -> StructureTarget`

Builds a `StructureTarget` from a flat-world DataFrame with columns `x, y, z, mat`
(the output of `MinecraftBuilds.get_flat_world_table`, or a user CSV). Each `mat` is
normalized by `normalize_block_name` then converted by `name_to_id`; rows that cannot be
converted fall back to `"minecraft:stone"`.

## `compute_build_order(target) -> list[(int,int,int)]`

Bottom-up order: the bottom layer first (it rests on the scaffold), then any block with an
already-placed orthogonal neighbour, wave by wave. Blocks with no orthogonal support are
appended deterministically by `(y, x, z)`; the environment can still place them via its
broader diagonal/floating support search.

## `_dist_to_bbox(position, target) -> float`

Euclidean distance from a position to the bounding box (0 inside). Used by the
`flew_away` guard.
