# utils

Session setup helpers shared by `train.py` and `run.py`.

**File:** `src/utils.py`  
**Depends on:** [`builds_dataset`](builds_dataset.md), [`inventory`](inventory.md), [`item_registry`](item_registry.md), [`reward`](reward.md)

---

## `load_structure`

```python
def load_structure(
    structure: str,
    base_y: int = -61,
    max_slots: int = 36,
) -> tuple[Inventory, StructureTarget]
```

Loads the player inventory and precomputed reward target for a named structure.

| Parameter | Default | Description |
|---|---|---|
| `structure` | — | Dataset structure name (e.g. `"dwarven-knife"`) |
| `base_y` | `-61` | Y coordinate where the lowest block is placed (grass level on superflat) |
| `max_slots` | `36` | Maximum number of unique block types kept in the inventory (hotbar + main inventory) |

### What it does

1. Queries `MinecraftBuilds` for dimensions and per-block counts.
2. Normalises every block name with `normalize_block_name` to strip grabcraft state suffixes.
3. Merges duplicates (e.g. `"Oak Door (Facing East)"` and `"Oak Door (Facing North)"` → `"Oak Door"`).
4. Sorts types by count descending; truncates to `max_slots` if needed.
5. Builds an `Inventory` with each type assigned to a consecutive slot (hotbar first, then main inventory).
6. Calls `get_flat_world_table` to remap coordinates to the flat world and builds a `StructureTarget` with `prepare_target`.

Prints a summary to stdout: structure dimensions, inventory slot assignments, and target bounding box.

**Raises:** `ValueError` (from `MinecraftBuilds`) if the structure name is not found.

### Example

```python
from utils import load_structure

inv, tgt = load_structure("dwarven-knife")
# inv  → Inventory ready to inject into the environment
# tgt  → StructureTarget for compute_reward / is_terminal
```

---

## `clean_craftground_saves`

```python
def clean_craftground_saves(env_path: str | None = None) -> None
```

Deletes all world save directories left over from previous craftground sessions.

| Parameter | Default | Description |
|---|---|---|
| `env_path` | `None` | Path to the craftground `MinecraftEnv` directory. When `None`, auto-detected from the installed `craftground` package |

craftground creates a new save directory for every session. Stale saves accumulate on disk and can cause conflicts on the next start. Call this once before creating the environment.

If the saves directory does not exist, the function returns silently. If the craftground package cannot be found and `env_path` is `None`, a warning is printed and the function returns without error.

### Example

```python
from utils import clean_craftground_saves

clean_craftground_saves()          # auto-detect path
clean_craftground_saves("/custom/path/to/MinecraftEnv")
```
