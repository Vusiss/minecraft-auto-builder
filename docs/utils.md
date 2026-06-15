# utils

`src/utils.py` — structure/inventory loading, training-pool selection, and craftground
cleanup. Shared by `train.py` and `run.py`. Depends on
[builds_dataset](builds_dataset.md), [inventory](inventory.md),
[item_registry](item_registry.md), [reward](reward.md).

A single `MinecraftBuilds` instance is cached per process (`_get_db`) so the parquet file
is read once even when many structures are loaded.

## `load_structure(structure, base_y=-60, max_slots=36, verbose=True) -> (Inventory, StructureTarget)`

Loads a dataset structure. Normalizes block names, merges duplicates, builds an inventory
(types sorted by count, hotbar first), and builds a `StructureTarget` from the flat-world
table. Raises `ValueError` if the name is not found.

## `load_structure_from_file(path, base_y=-60, max_slots=36, verbose=True) -> (Inventory, StructureTarget)`

Same, for an arbitrary CSV schematic with columns `x,y,z,mat`. Coordinates are normalized
to the world origin (x,z ≥ 0, lowest y → `base_y`). Raises `ValueError` on missing columns
or an empty file.

## `resolve_structure(spec, verbose=True) -> (Inventory, StructureTarget, name)`

Routes a `.csv` path (or any existing file) to `load_structure_from_file`, otherwise treats
`spec` as a dataset name. Returns the display name as the third element.

## `select_structure_pool(n=24, *, min_blocks=20, max_blocks=200, max_footprint=20, max_layers=10, max_block_types=9, seed=0) -> list[str]`

Deterministic training-pool selection. Filters by block count, footprint, layer count,
`fill` volume, and (after normalization) at most `max_block_types` distinct block types so
the palette fits in the hotbar. The block-type filter is computed only for the structures
that already pass the size filters. If more than `n` qualify, a seeded RNG picks `n`.

## `clean_craftground_saves(env_path=None)`

Removes stale `/tmp/minecraftrl_*.sock` files and old world-save directories. Stale sockets
make every parallel env fall back to the same port, so only one server starts. Auto-detects
the craftground path when `env_path` is `None`.

## `clean_build_caches(env_path=None)`

Repairs craftground build artifacts corrupted by an interrupted (Ctrl-C) Gradle/cmake run:
removes a truncated Kotlin incremental cache, and repopulates the GLM cmake dependency from
the nix `GLM_INCLUDE_DIR` package when `_deps/glm-src` is missing or incomplete. Only
touches entries showing signs of truncation, so it is safe to call on every startup.
