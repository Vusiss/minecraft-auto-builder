from __future__ import annotations
from dataclasses import dataclass
from typing import Union

from item_registry import name_to_id


class Slot:
    HOTBAR_0 = 0
    HOTBAR_1 = 1
    HOTBAR_2 = 2
    HOTBAR_3 = 3
    HOTBAR_4 = 4
    HOTBAR_5 = 5
    HOTBAR_6 = 6
    HOTBAR_7 = 7
    HOTBAR_8 = 8
    INV_START  = 9
    INV_END    = 35
    BOOTS      = 36
    LEGGINGS   = 37
    CHESTPLATE = 38
    HELMET     = 39
    OFFHAND    = 40


@dataclass
class ItemStack:
    name: str
    count: int = 64
    slot: int | None = None
    nbt: str = ""

    @property
    def item_id(self) -> str:
        return name_to_id(self.name)

    def to_command(self, slot: int) -> str:
        nbt_part = self.nbt if self.nbt else ""
        return (
            f"/item replace entity @p container.{slot} "
            f"with {self.item_id}{nbt_part} {self.count}"
        )

    def __repr__(self) -> str:
        return f"ItemStack({self.name!r}, count={self.count}, slot={self.slot})"


class Inventory:
    def __init__(
        self,
        items: Union[list, dict],
        default_count: int = 64,
        start_slot: int = Slot.HOTBAR_0,
    ):
        self.default_count = default_count
        self._stacks: list[tuple[int, ItemStack]] = []

        if isinstance(items, dict):
            for slot, item in items.items():
                stack = self._to_stack(item, default_count)
                self._stacks.append((int(slot), stack))
        elif isinstance(items, list):
            auto_slot = start_slot
            for item in items:
                stack = self._to_stack(item, default_count)
                if stack.slot is not None:
                    self._stacks.append((stack.slot, stack))
                else:
                    self._stacks.append((auto_slot, stack))
                    auto_slot += 1
        else:
            raise TypeError(f"items must be list or dict, not {type(items).__name__}")

    @staticmethod
    def _to_stack(item, default_count: int) -> ItemStack:
        if isinstance(item, str):
            return ItemStack(item, count=default_count)
        if isinstance(item, ItemStack):
            return item
        raise TypeError(f"Expected str or ItemStack, not {type(item).__name__}")

    def commands(self) -> list[str]:
        return [stack.to_command(slot) for slot, stack in self._stacks]

    def reset_options(self, fast_reset: bool = True) -> dict:
        return {
            "fast_reset": fast_reset,
            "extra_commands": self.commands(),
        }

    def apply(self, env) -> None:
        env.add_commands(self.commands())

    def apply_after_reset(self, env) -> tuple:
        from craftground.environment.action_space import no_op, no_op_v2
        import gymnasium
        self.apply(env)
        if isinstance(env.action_space, gymnasium.spaces.Dict):
            return env.step(no_op_v2())
        return env.step(no_op())

    def __repr__(self) -> str:
        lines = [f"Inventory({len(self._stacks)} items):"]
        for slot, stack in sorted(self._stacks):
            lines.append(f"  [{_slot_label(slot):>12}] {stack.item_id} ×{stack.count}")
        return "\n".join(lines)


def _slot_label(slot: int) -> str:
    if 0 <= slot <= 8:
        return f"hotbar {slot}"
    if 9 <= slot <= 35:
        return f"inv {slot}"
    return {36: "boots", 37: "leggings", 38: "chestplate",
            39: "helmet", 40: "offhand"}.get(slot, str(slot))


def clear_inventory(env=None) -> list[str]:
    cmds = ["/clear @p"]
    if env is not None:
        env.add_commands(cmds)
    return cmds


def hotbar(*items, default_count: int = 64) -> Inventory:
    if len(items) > 9:
        raise ValueError("Hotbar only has 9 slots (0–8).")
    return Inventory(list(items), default_count=default_count, start_slot=0)


def from_dict(slot_item_map: dict, default_count: int = 64) -> Inventory:
    return Inventory(slot_item_map, default_count=default_count)
