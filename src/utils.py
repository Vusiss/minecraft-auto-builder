from __future__ import annotations

from builds_dataset import MinecraftBuilds
from inventory import Inventory, ItemStack
from item_registry import normalize_block_name
from reward import StructureTarget, prepare_target

_MAX_INVENTORY_SLOTS = 36
_FLAT_WORLD_BASE_Y   = -61


def load_structure(
    structure: str,
    base_y: int = _FLAT_WORLD_BASE_Y,
    max_slots: int = _MAX_INVENTORY_SLOTS,
) -> tuple[Inventory, StructureTarget]:
    db = MinecraftBuilds()

    dims   = db.get_dimensions(structure)
    counts = db.get_block_counts(structure)

    print(f"\n  Structure  : {structure}")
    print(f"  Dimensions : {dims['x_size']} × {dims['y_size']} × {dims['z_size']} blocks")
    print(f"  Total      : {dims['total_blocks']:,} blocks, {len(counts)} raw types")

    merged: dict[str, int] = {}
    skipped = 0
    for _, row in counts.iterrows():
        clean = normalize_block_name(row["mat"])
        if not clean:
            skipped += 1
            continue
        merged[clean] = merged.get(clean, 0) + int(row["count"])

    if skipped:
        print(f"  Skipped {skipped} corrupted entries.")

    sorted_blocks = sorted(merged.items(), key=lambda x: x[1], reverse=True)

    if len(sorted_blocks) > max_slots:
        print(f"  Too many types ({len(sorted_blocks)}), keeping {max_slots} most common.")
        sorted_blocks = sorted_blocks[:max_slots]

    print(f"\n  Inventory ({len(sorted_blocks)} unique types):")
    items = []
    for i, (name, qty) in enumerate(sorted_blocks):
        label = f"hotbar {i}" if i <= 8 else f"inv {i}"
        print(f"    [{label:>8}] {name:<42}  (×{qty} in build)")
        items.append(ItemStack(name, count=64, slot=i))

    inv = Inventory(items)

    df  = db.get_flat_world_table(structure, base_y=base_y)
    tgt = prepare_target(df)
    print(
        f"\n  Target     : {tgt.total} blocks  "
        f"bbox x={tgt.x_min}..{tgt.x_max}  "
        f"y={tgt.y_min}..{tgt.y_max}  "
        f"z={tgt.z_min}..{tgt.z_max}"
    )

    return inv, tgt


def clean_craftground_saves(env_path: str | None = None) -> None:
    import os
    import shutil

    if env_path is None:
        try:
            import craftground as _cg
            import importlib.resources
            env_path = str(importlib.resources.files(_cg).joinpath("MinecraftEnv"))
        except Exception:
            print("  [clean_saves] Cannot find env_path — skipping cleanup.")
            return

    saves_dir = os.path.join(env_path, "run", "saves")
    if not os.path.isdir(saves_dir):
        return

    removed = 0
    for world in os.listdir(saves_dir):
        world_path = os.path.join(saves_dir, world)
        if os.path.isdir(world_path):
            shutil.rmtree(world_path, ignore_errors=True)
            removed += 1

    if removed:
        print(
            f"  [clean_saves] Removed {removed} save "
            f"director{'y' if removed == 1 else 'ies'}."
        )
