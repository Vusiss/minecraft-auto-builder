# inventory

`src/inventory.py` — builds the player's starting inventory and the Minecraft commands
that fill it. Depends on [item_registry](item_registry.md).

## `Slot`

Integer constants for player container slots: `HOTBAR_0` (0), `INV_START` (9),
`INV_END` (35), `BOOTS` (36), `LEGGINGS` (37), `CHESTPLATE` (38), `HELMET` (39),
`OFFHAND` (40).

## `ItemStack`

```python
@dataclass
class ItemStack:
    name: str
    count: int = 64
    slot: int | None = None
    nbt: str = ""
```

`item_id` resolves `name` via `name_to_id`. `to_command(slot)` returns
`item replace entity @p container.<slot> with <item_id><nbt> <count>`.

## `Inventory(items, default_count=64, start_slot=Slot.HOTBAR_0)`

`items` is a list (auto-assigned to consecutive slots from `start_slot`; an `ItemStack`
with an explicit `slot` keeps it and does not advance the counter) or a `{slot: item}`
dict. Raises `TypeError` otherwise.

| Method | Behaviour |
|--------|-----------|
| `commands()` | List of `item replace` commands for all stacks. |
| `apply(env)` | Queue those commands for the next step. |
| `apply_after_reset(env)` | Apply the inventory then run one no-op step (reliable first-episode setup, since `reset` extra-commands can be dropped on first server start). Returns the no-op step result. |

`_slot_label` renders a readable slot name for `__repr__`.
