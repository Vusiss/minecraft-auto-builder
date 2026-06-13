# item_registry

`src/item_registry.py` — block/item name resolution. Used by
[inventory](inventory.md), [reward](reward.md), and [utils](utils.md).

## `normalize_block_name(raw) -> str`

Strips the parenthesized block-state suffix the grabcraft dataset appends to names, and
trims whitespace. Handles unclosed parentheses (common in the dump). An empty return value
marks a corrupted entry the caller should skip.

| Raw | Normalized |
|-----|-----------|
| `"Oak Leaves (No Decay and Check Decay)"` | `"Oak Leaves"` |
| `"Spruce Wood Slab (Upper)"` | `"Spruce Wood Slab"` |
| `" (Jungle Wood, Bottom)"` | `""` |

## `name_to_id(name) -> str`

Resolves a name to a `namespace:id`:

1. If `name` already contains `":"`, return it lowercased (already an id, mod namespaces
   included).
2. Look the lowercase name up in `_ITEM_REGISTRY` (a hand-curated map of ~170 pre-1.13
   grabcraft aliases, e.g. `"oak wood plank" -> minecraft:oak_planks`, `"steak" ->
   minecraft:cooked_beef`).
3. Otherwise auto-convert: non-alphanumeric runs become `_`, stripped, prefixed with
   `minecraft:`.

Raises `ValueError` on an empty name. For dataset names, call `normalize_block_name` first.
