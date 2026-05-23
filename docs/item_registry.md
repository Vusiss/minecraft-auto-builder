# item_registry

Block and item name resolution for the Minecraft auto-builder.

**File:** `src/item_registry.py`

---

## Overview

Provides two utilities:

- `normalize_block_name` — strips block-state metadata from grabcraft dataset names
- `name_to_id` — converts a human-readable name to a Minecraft item ID

Both functions rely on `_ITEM_REGISTRY`, a hand-curated dictionary that maps lowercase display names to their canonical `minecraft:<id>` strings. The registry covers ~170 entries across stone, wood, planks, stairs, slabs, fences, doors, leaves, dirt, bricks, glass, ores, metals, tools, armour, food, and miscellaneous items.

---

## `_ITEM_REGISTRY`

```python
_ITEM_REGISTRY: dict[str, str]
```

Dictionary mapping lowercase display names (including grabcraft-style aliases) to `minecraft:` item IDs.

**Examples of handled aliases:**

| Input name | Resolved ID |
|---|---|
| `"stone bricks"` | `minecraft:stone_bricks` |
| `"oak wood plank"` | `minecraft:oak_planks` |
| `"dark oak wood stairs"` | `minecraft:dark_oak_stairs` |
| `"steak"` | `minecraft:cooked_beef` |
| `"pickaxe"` | `minecraft:iron_pickaxe` |

The registry is intentionally focused on exceptions and pre-1.13 grabcraft aliases. Names not in the registry fall back to automatic conversion in `name_to_id`.

---

## `normalize_block_name`

```python
def normalize_block_name(raw: str) -> str
```

Strips block-state metadata appended in parentheses by the grabcraft dataset. The dataset stores state information as part of the block name, but the item ID does not encode state — this function removes it before any further processing.

**Examples:**

| Raw name | Normalized |
|---|---|
| `"Oak Leaves (No Decay and Check Decay)"` | `"Oak Leaves"` |
| `"Spruce Wood Stairs (East, Normal)"` | `"Spruce Wood Stairs"` |
| `"Oak Door (Hinge Left, Unpowered, Upper"` | `"Oak Door"` |
| `" Spruce Wood Slab (Upper)"` | `"Spruce Wood Slab"` |
| `" (Jungle Wood, Bottom)"` | `""` |

**Returns:** cleaned string. An empty return value signals a corrupted dataset entry — the caller should skip it:

```python
clean = normalize_block_name(row["mat"])
if not clean:
    continue
```

**Note:** handles unclosed parentheses (common in the grabcraft dump).

---

## `name_to_id`

```python
def name_to_id(name: str) -> str
```

Converts a block or item name to a Minecraft item ID string.

**Resolution order:**

1. If `name` already contains `":"`, return `name.lower()` unchanged (already a valid ID, including mod namespaces like `mymod:my_block`).
2. Look up the lowercase name in `_ITEM_REGISTRY`.
3. **Auto-convert:** replace all non-alphanumeric characters with `_`, strip leading/trailing underscores, and prepend `minecraft:`.

**Examples:**

| Input | Output |
|---|---|
| `"Cobblestone"` | `"minecraft:cobblestone"` |
| `"Stone Bricks"` | `"minecraft:stone_bricks"` |
| `"minecraft:oak_log"` | `"minecraft:oak_log"` |
| `"Oak Fence Gate"` | `"minecraft:oak_fence_gate"` |
| `"mymod:custom_block"` | `"mymod:custom_block"` |

**Raises:** `ValueError` if `name` is an empty string.

**Important:** for names sourced from the grabcraft dataset, always call `normalize_block_name` first to strip block-state suffixes before passing the result to `name_to_id`.
