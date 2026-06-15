# builds_dataset

`src/builds_dataset.py` — interface to the `minecraft_builds` HuggingFace dataset
(<https://huggingface.co/datasets/mattismegevand/minecraft_builds>, source: grabcraft.com,
~14.8 M rows). Used by [utils](utils.md).

Dataset columns: `x`, `y`, `z` (int), `mat` (block name, e.g. `"Oak Door (Facing East)"`),
`structure` (name).

## `MinecraftBuilds(cache_path=None, auto_download=True)`

The DataFrame is loaded lazily on first access; the parquet file defaults to
`src/.cache/minecraft_structures.parquet` and is downloaded if missing.

| Method | Returns |
|--------|---------|
| `list_structures()` | Sorted list of all structure names. |
| `search_structures(query, limit=20)` | Case-insensitive substring match over names. |
| `get_block_counts(structure)` | DataFrame `mat, count`, sorted by count descending. |
| `get_dimensions(structure)` | `{x_size, y_size, z_size, total_blocks}`. |
| `get_flat_world_table(structure, base_y=-61)` | Block table with coordinates normalized for a flat world (x,z → 0, lowest y → `base_y`), sorted bottom-up. |
| `download(force=False)` | Fetch the parquet file to the cache. |
| `load()` | Read the parquet into a DataFrame. |

`_get_structure_df` raises `ValueError` with similar-name hints when a structure is not
found. Methods that take a structure name go through it, so they raise the same way.
