# builds_dataset

Interface to the `minecraft_builds` HuggingFace dataset.

**File:** `src/builds_dataset.py`  
**Dataset:** <https://huggingface.co/datasets/mattismegevand/minecraft_builds>  
**Source:** grabcraft.com · **Licence:** MIT · **Size:** ~14.8 M rows, 16.9 MB (Parquet)

---

## Dataset schema

| Column | Type | Description |
|---|---|---|
| `x` | `int64` | Block X coordinate |
| `y` | `int64` | Block Y coordinate (height) |
| `z` | `int64` | Block Z coordinate |
| `mat` | `string` | Block name, e.g. `"Cobblestone"`, `"Oak Door (Facing East)"` |
| `structure` | `string` | Structure name, e.g. `"small-seashore-house-2"` |

---

## Quick start

```python
from builds_dataset import MinecraftBuilds

db = MinecraftBuilds()                              # downloads on first call (~17 MB)

names  = db.list_structures()                       # sorted list of all structure names
blocks = db.get_block_list("small-seashore-house-2")   # unique block names
table  = db.get_structure_table("small-seashore-house-2")  # DataFrame x,y,z,mat
```

Module-level shorthand functions are also available without constructing an object:

```python
from builds_dataset import get_block_list, list_structures, search_structures

blocks = get_block_list("small-seashore-house-2")
```

---

## Constants

### `DATASET_URL`

Full URL to the Parquet file on HuggingFace. Used internally by `MinecraftBuilds.download`.

### `DEFAULT_CACHE_DIR` / `DEFAULT_CACHE_FILE`

Default cache location: `.cache/minecraft_structures.parquet` placed next to `builds_dataset.py`. Override by passing `cache_path` to the constructor.

---

## `MinecraftBuilds`

```python
class MinecraftBuilds
```

Main interface to the dataset. The underlying DataFrame is **lazily loaded** — it is read from disk (and optionally downloaded) only on the first data access.

### Constructor

```python
MinecraftBuilds(
    cache_path: str | Path | None = None,
    auto_download: bool = True,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `cache_path` | `str \| Path \| None` | `None` | Path to the local Parquet file; defaults to `DEFAULT_CACHE_FILE` |
| `auto_download` | `bool` | `True` | Automatically download if the file is missing |

---

### Query methods

#### `list_structures`

```python
def list_structures(self) -> list[str]
```

Returns a sorted list of all structure names present in the dataset.

```python
names = db.list_structures()
# ['abandoned-house', 'barn', 'castle', ...]
```

#### `search_structures`

```python
def search_structures(self, query: str, limit: int = 20) -> list[str]
```

Case-insensitive substring search over all structure names.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `query` | `str` | — | Substring to search for |
| `limit` | `int` | `20` | Maximum number of results returned |

```python
db.search_structures("house")
# ['cottage-house', 'farm-house', 'small-seashore-house-2', ...]
```

#### `get_block_list`

```python
def get_block_list(self, structure: str) -> list[str]
```

Returns a sorted list of unique block names required to build the structure (raw names as stored in the dataset, including state suffixes).

**Raises:** `ValueError` if the structure name is not found. The error message includes a list of similar names as a hint.

```python
blocks = db.get_block_list("small-seashore-house-2")
# ['Cobblestone', 'Oak Door (Facing East)', 'Oak Log', ...]
```

#### `get_structure_table`

```python
def get_structure_table(self, structure: str) -> pd.DataFrame
```

Returns a DataFrame with every block of the structure, sorted by `y` (height), then `x`, then `z`.

**Columns:** `x`, `y`, `z`, `mat`

**Raises:** `ValueError` if the structure is not found.

```python
table = db.get_structure_table("small-seashore-house-2")
print(table.head())
#    x  y  z          mat
# 0  1  1  1  Cobblestone
# 1  2  1  1  Cobblestone
```

#### `get_block_counts`

```python
def get_block_counts(self, structure: str) -> pd.DataFrame
```

Returns a DataFrame with one row per unique block type, sorted by count descending.

**Columns:** `mat`, `count`

**Raises:** `ValueError` if the structure is not found.

```python
counts = db.get_block_counts("small-seashore-house-2")
#             mat  count
# 0   Cobblestone     48
# 1       Oak Log     32
```

#### `get_dimensions`

```python
def get_dimensions(self, structure: str) -> dict
```

Returns the axis-aligned bounding box of the structure.

**Keys:** `x_size`, `y_size`, `z_size`, `total_blocks`

**Raises:** `ValueError` if the structure is not found.

```python
dims = db.get_dimensions("small-seashore-house-2")
# {'x_size': 12, 'y_size': 8, 'z_size': 10, 'total_blocks': 347}
```

#### `get_flat_world_table`

```python
def get_flat_world_table(self, structure: str, base_y: int = -61) -> pd.DataFrame
```

Returns the structure block table with coordinates remapped for a flat world. Used by [`reward.prepare_target`](reward.md#prepare_target) to build the reward target.

**Remapping rules:**

- `y` — translated so the lowest block sits at `base_y`
- `x` — translated so `x_min → 0`
- `z` — translated so `z_min → 0`

**Columns:** `x`, `y`, `z`, `mat` sorted bottom-to-top (ascending `y`), then by `x`, `z`.

**Raises:** `ValueError` if the structure is not found.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `structure` | `str` | — | Structure name |
| `base_y` | `int` | `-61` | Y coordinate where the lowest block should be placed (grass level on superflat) |

```python
df = db.get_flat_world_table("small-seashore-house-2")
# x starts at 0, y starts at -61
```

---

### Download and loading

#### `download`

```python
def download(self, force: bool = False) -> Path
```

Downloads the Parquet file from `DATASET_URL` and saves it to `self.cache_path`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `force` | `bool` | `False` | Re-download even if the file already exists |

Prints progress to stdout (MB downloaded / total). Returns the path to the saved file.

**Raises:** `ConnectionError` if the download fails.

#### `load`

```python
def load(self) -> pd.DataFrame
```

Reads the Parquet file from `self.cache_path` into a DataFrame using `pyarrow`.

If the file is missing and `auto_download=True`, calls `download()` first.

**Raises:** `FileNotFoundError` if the file is missing and `auto_download=False`.

---

## Module-level shorthand functions

These functions use a shared singleton `MinecraftBuilds` instance so no manual construction is needed.

### `list_structures`

```python
def list_structures() -> list[str]
```

Equivalent to `MinecraftBuilds().list_structures()`.

### `search_structures`

```python
def search_structures(query: str, limit: int = 20) -> list[str]
```

Equivalent to `MinecraftBuilds().search_structures(query, limit)`.

### `get_block_list`

```python
def get_block_list(structure: str) -> list[str]
```

Equivalent to `MinecraftBuilds().get_block_list(structure)`.

### `get_structure_table`

```python
def get_structure_table(structure: str) -> pd.DataFrame
```

Equivalent to `MinecraftBuilds().get_structure_table(structure)`.

---

## CLI

`builds_dataset.py` can be run directly from the `src/` directory.

```
python builds_dataset.py list [query]        # list all structures (or filter by query)
python builds_dataset.py blocks <structure>  # dimensions + unique block list
python builds_dataset.py table  <structure>  # full x,y,z,mat table (first 40 rows)
python builds_dataset.py info   <structure>  # dimensions + block count breakdown
```

Running with no arguments prints the total structure count and the first 10 names.
