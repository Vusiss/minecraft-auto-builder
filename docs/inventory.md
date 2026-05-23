# inventory

Player inventory construction and craftground integration.

**File:** `src/inventory.py`  
**Depends on:** [`item_registry`](item_registry.md)

---

## Overview

Provides three public types and several factory / utility functions for setting up the player's in-game inventory:

- `Slot` — named constants for all 41 container slot numbers
- `ItemStack` — a single item in one slot
- `Inventory` — a collection of `ItemStack`s with craftground integration

Internally, each item is converted to a `/item replace entity @p container.N` Minecraft command. These commands are queued into the craftground environment either on `env.reset()` or on the next `env.step()`.

---

## `Slot`

```python
class Slot
```

Integer constants for Minecraft player container slot indices (as used by `@p container.N`).

| Constant | Value | Description |
|---|---|---|
| `HOTBAR_0` … `HOTBAR_8` | 0 – 8 | Hotbar slots (visible at the bottom of the screen) |
| `INV_START` | 9 | First slot of the main inventory |
| `INV_END` | 35 | Last slot of the main inventory |
| `BOOTS` | 36 | Armour — boots |
| `LEGGINGS` | 37 | Armour — leggings |
| `CHESTPLATE` | 38 | Armour — chestplate |
| `HELMET` | 39 | Armour — helmet |
| `OFFHAND` | 40 | Off-hand slot |

---

## `ItemStack`

```python
@dataclass
class ItemStack:
    name: str
    count: int = 64
    slot: int | None = None
    nbt: str = ""
```

Represents a stack of items placed in a single inventory slot.

### Fields

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | — | Display name or Minecraft ID (e.g. `"Cobblestone"` / `"minecraft:cobblestone"`) |
| `count` | `int` | `64` | Number of items in the stack (1 – 64) |
| `slot` | `int \| None` | `None` | Target slot number; `None` = auto-assigned by `Inventory` |
| `nbt` | `str` | `""` | Optional raw NBT tag string appended to the item command |

### Properties

#### `item_id`

```python
@property
def item_id(self) -> str
```

Returns the resolved Minecraft item ID for `name` by calling `name_to_id`. See [`item_registry`](item_registry.md#name_to_id).

### Methods

#### `to_command`

```python
def to_command(self, slot: int) -> str
```

Generates the Minecraft command that places this item into the given slot number.

**Output format:**
```
/item replace entity @p container.<slot> with <item_id>[<nbt>] <count>
```

---

## `Inventory`

```python
class Inventory
```

Defines the player's full starting inventory as an ordered collection of `ItemStack`s, and provides craftground integration methods.

### Constructor

```python
Inventory(
    items: list | dict,
    default_count: int = 64,
    start_slot: int = Slot.HOTBAR_0,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `items` | `list \| dict` | — | Item list or slot-keyed dictionary (see formats below) |
| `default_count` | `int` | `64` | Stack size used for string entries that don't specify a count |
| `start_slot` | `int` | `0` | First hotbar slot used when auto-assigning slots from a list |

**Accepted list formats:**

```python
# Strings — auto-assigned to consecutive slots starting at start_slot
Inventory(["Cobblestone", "Oak Fence", "Torch"])

# Mixed strings and ItemStacks
Inventory([
    "Cobblestone",
    ItemStack("Oak Fence", count=32),
    ItemStack("Diamond Sword", count=1, slot=Slot.OFFHAND),
])
```

`ItemStack`s with an explicit `slot` value are placed at that slot and do **not** advance the auto-slot counter.

**Dictionary format:**

```python
Inventory({0: "Cobblestone", 1: "Oak Fence", Slot.HELMET: "Iron Helmet"})
```

**Raises:** `TypeError` if `items` is neither a `list` nor a `dict`.

### Methods

#### `commands`

```python
def commands(self) -> list[str]
```

Returns the list of `/item replace` Minecraft commands for all stacks.

#### `reset_options`

```python
def reset_options(self, fast_reset: bool = True) -> dict
```

Returns a dictionary ready to be passed as the `options` argument to `env.reset()`.

```python
obs, info = env.reset(options=inventory.reset_options())
```

The returned dict has the form `{"fast_reset": bool, "extra_commands": list[str]}`.

> **Note:** `extra_commands` passed via `reset_options` are **ignored on the very first server start**. Use `apply_after_reset` for reliable first-episode inventory setup.

#### `apply`

```python
def apply(self, env) -> None
```

Queues all inventory commands into the environment. They will be executed on the **next** `env.step()` call.

```python
obs, info = env.reset()
inventory.apply(env)
obs, reward, done, truncated, info = env.step(action)
```

#### `apply_after_reset`

```python
def apply_after_reset(self, env) -> tuple
```

Applies the inventory immediately after `env.reset()` by executing one no-op step. This is the most reliable way to initialise the inventory, since `extra_commands` in `reset_options` can be silently ignored on first server start.

Returns `(obs, reward, done, truncated, info)` from the no-op step.

```python
obs, info = env.reset()
obs, reward, done, truncated, info = inventory.apply_after_reset(env)
```

Automatically detects whether the environment uses action-space V1 (MultiDiscrete/Box) or V2 (Dict) and calls the appropriate `no_op` function.

---

## Module-level functions

### `clear_inventory`

```python
def clear_inventory(env=None) -> list[str]
```

Returns `["/clear @p"]`. If `env` is provided, also queues the command immediately via `env.add_commands`.

### `hotbar`

```python
def hotbar(*items, default_count: int = 64) -> Inventory
```

Shorthand factory that fills consecutive hotbar slots (0 – 8) with the given items.

```python
inv = hotbar("Cobblestone", "Oak Fence", "Torch")
```

**Raises:** `ValueError` if more than 9 items are provided.

### `from_dict`

```python
def from_dict(slot_item_map: dict, default_count: int = 64) -> Inventory
```

Creates an `Inventory` from a `{slot: name}` dictionary.

```python
inv = from_dict({0: "Iron Sword", Slot.HELMET: "Iron Helmet"})
```
