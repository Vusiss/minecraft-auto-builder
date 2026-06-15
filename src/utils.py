from __future__ import annotations

from pathlib import Path

import numpy as np

from builds_dataset import MinecraftBuilds
from inventory import Inventory, ItemStack
from item_registry import normalize_block_name
from reward import StructureTarget, prepare_target

_MAX_INVENTORY_SLOTS = 36
_FLAT_WORLD_BASE_Y = -60
_FILL_VOLUME_LIMIT = 32_768

_DB: MinecraftBuilds | None = None


def _get_db() -> MinecraftBuilds:
    global _DB
    if _DB is None:
        _DB = MinecraftBuilds()
    return _DB


def _build_inventory(merged: dict[str, int], max_slots: int, verbose: bool) -> Inventory:
    sorted_blocks = sorted(merged.items(), key=lambda x: x[1], reverse=True)

    if len(sorted_blocks) > max_slots:
        if verbose:
            print(f"  Too many types ({len(sorted_blocks)}), keeping {max_slots} most common.")
        sorted_blocks = sorted_blocks[:max_slots]

    if verbose:
        print(f"\n  Inventory ({len(sorted_blocks)} unique types):")
        for i, (name, qty) in enumerate(sorted_blocks):
            label = f"hotbar {i}" if i <= 8 else f"inv {i}"
            print(f"    [{label:>8}] {name:<42}  (x{qty} in build)")

    items = [ItemStack(name, count=64, slot=i) for i, (name, _) in enumerate(sorted_blocks)]
    return Inventory(items)


def load_structure(
    structure: str,
    base_y: int = _FLAT_WORLD_BASE_Y,
    max_slots: int = _MAX_INVENTORY_SLOTS,
    verbose: bool = True,
) -> tuple[Inventory, StructureTarget]:
    db = _get_db()
    dims = db.get_dimensions(structure)
    counts = db.get_block_counts(structure)

    if verbose:
        print(f"\n  Structure  : {structure}")
        print(f"  Dimensions : {dims['x_size']} x {dims['y_size']} x {dims['z_size']} blocks")
        print(f"  Total      : {dims['total_blocks']:,} blocks, {len(counts)} raw types")

    merged: dict[str, int] = {}
    skipped = 0
    for _, row in counts.iterrows():
        clean = normalize_block_name(row["mat"])
        if not clean:
            skipped += 1
            continue
        merged[clean] = merged.get(clean, 0) + int(row["count"])

    if skipped and verbose:
        print(f"  Skipped {skipped} corrupted entries.")

    inv = _build_inventory(merged, max_slots, verbose)
    tgt = prepare_target(db.get_flat_world_table(structure, base_y=base_y))

    if verbose:
        print(
            f"\n  Target     : {tgt.total} blocks  "
            f"bbox x={tgt.x_min}..{tgt.x_max}  "
            f"y={tgt.y_min}..{tgt.y_max}  z={tgt.z_min}..{tgt.z_max}"
        )
    return inv, tgt


def load_structure_from_file(
    path: str | Path,
    base_y: int = _FLAT_WORLD_BASE_Y,
    max_slots: int = _MAX_INVENTORY_SLOTS,
    verbose: bool = True,
) -> tuple[Inventory, StructureTarget]:
    import pandas as pd

    p = Path(path)
    df = pd.read_csv(p)
    missing = {"x", "y", "z", "mat"} - set(df.columns)
    if missing:
        raise ValueError(f"Schematic {p}: missing columns {sorted(missing)} (need x,y,z,mat)")
    if len(df) == 0:
        raise ValueError(f"Schematic {p} is empty")

    df = df.copy()
    df["y"] = df["y"].astype(int) + (base_y - int(df["y"].min()))
    df["x"] = df["x"].astype(int) - int(df["x"].min())
    df["z"] = df["z"].astype(int) - int(df["z"].min())

    tgt = prepare_target(df[["x", "y", "z", "mat"]])

    merged: dict[str, int] = {}
    for mat, count in df["mat"].astype(str).value_counts().items():
        clean = normalize_block_name(mat)
        if clean:
            merged[clean] = merged.get(clean, 0) + int(count)
    inv = _build_inventory(merged or {"minecraft:stone": tgt.total}, max_slots, verbose)

    if verbose:
        print(
            f"\n  Schematic  : {p}  ({tgt.total} blocks)  "
            f"bbox x={tgt.x_min}..{tgt.x_max}  "
            f"y={tgt.y_min}..{tgt.y_max}  z={tgt.z_min}..{tgt.z_max}"
        )
    return inv, tgt


def resolve_structure(spec: str, verbose: bool = True) -> tuple[Inventory, StructureTarget, str]:
    p = Path(spec)
    if spec.endswith(".csv") or p.is_file():
        inv, tgt = load_structure_from_file(spec, verbose=verbose)
        return inv, tgt, p.stem
    inv, tgt = load_structure(spec, verbose=verbose)
    return inv, tgt, spec


def _unique_block_types(mats) -> int:
    return len({n for n in (normalize_block_name(str(m)) for m in mats) if n})


def select_structure_pool(
    n: int = 24,
    *,
    min_blocks: int = 20,
    max_blocks: int = 200,
    max_footprint: int = 20,
    max_layers: int = 10,
    max_block_types: int = 9,
    seed: int = 0,
) -> list[str]:
    df = _get_db()._data
    g = df.groupby("structure").agg(
        x_min=("x", "min"), x_max=("x", "max"),
        y_min=("y", "min"), y_max=("y", "max"),
        z_min=("z", "min"), z_max=("z", "max"),
        total=("x", "size"),
    )
    xs = g["x_max"] - g["x_min"] + 1
    ys = g["y_max"] - g["y_min"] + 1
    zs = g["z_max"] - g["z_min"] + 1
    ok = g[
        (g["total"] >= min_blocks) & (g["total"] <= max_blocks)
        & (xs <= max_footprint) & (zs <= max_footprint)
        & (ys <= max_layers)
        & (xs * (ys + 1) * zs <= _FILL_VOLUME_LIMIT)
    ]
    candidates = set(ok.index)
    if not candidates:
        raise ValueError("No structure in the dataset matches the size filters")

    sub = df[df["structure"].isin(candidates)]
    raw_types = sub.groupby("structure")["mat"].nunique()
    mats_by_struct = sub.groupby("structure")["mat"].unique()
    names = []
    for s in candidates:
        if raw_types[s] <= max_block_types:
            names.append(s)
        elif _unique_block_types(mats_by_struct[s]) <= max_block_types:
            names.append(s)
    names.sort()
    if not names:
        raise ValueError(f"No structure matches the filters (incl. <={max_block_types} block types)")
    if len(names) > n:
        rng = np.random.default_rng(seed)
        names = [names[i] for i in sorted(rng.choice(len(names), size=n, replace=False))]
    return names


def _craftground_env_path() -> str | None:
    try:
        import craftground as _cg
        import importlib.resources
        return str(importlib.resources.files(_cg).joinpath("MinecraftEnv"))
    except Exception:
        return None


def clean_craftground_saves(env_path: str | None = None) -> None:
    import glob
    import os
    import shutil

    removed_socks = 0
    for sock in glob.glob("/tmp/minecraftrl_*.sock"):
        try:
            os.unlink(sock)
            removed_socks += 1
        except OSError:
            pass
    if removed_socks:
        print(f"  [clean_saves] Removed {removed_socks} stale socket file(s).")

    if env_path is None:
        env_path = _craftground_env_path()
        if env_path is None:
            print("  [clean_saves] Cannot find env_path, skipping save cleanup.")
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
        print(f"  [clean_saves] Removed {removed} save directory(ies).")


def clean_build_caches(env_path: str | None = None) -> None:
    import os
    import shutil

    if env_path is None:
        env_path = _craftground_env_path()
        if env_path is None:
            return

    cleaned: list[str] = []

    kotlin_lookups = os.path.join(
        env_path, "build", "kotlin", "compileKotlin",
        "cacheable", "caches-jvm", "lookups",
    )
    if os.path.isdir(kotlin_lookups):
        has_truncated = any(
            os.path.getsize(os.path.join(kotlin_lookups, f)) == 0
            for f in os.listdir(kotlin_lookups)
            if os.path.isfile(os.path.join(kotlin_lookups, f))
        )
        if has_truncated:
            shutil.rmtree(kotlin_lookups, ignore_errors=True)
            cleaned.append("Kotlin lookup cache (truncated)")

    glm_src = os.path.join(env_path, "_deps", "glm-src")
    glm_sub = os.path.join(env_path, "_deps", "glm-subbuild")
    glm_nix = os.environ.get("GLM_INCLUDE_DIR", "")

    glm_ok = (
        os.path.isfile(os.path.join(glm_src, "glm", "glm.hpp"))
        and os.path.isfile(os.path.join(glm_src, "CMakeLists.txt"))
    )
    if not glm_ok:
        shutil.rmtree(glm_src, ignore_errors=True)
        shutil.rmtree(glm_sub, ignore_errors=True)
        if glm_nix and os.path.isfile(os.path.join(glm_nix, "glm", "glm.hpp")):
            os.makedirs(glm_src, exist_ok=True)
            shutil.copytree(
                os.path.join(glm_nix, "glm"),
                os.path.join(glm_src, "glm"),
                dirs_exist_ok=True,
            )
            with open(os.path.join(glm_src, "CMakeLists.txt"), "w") as f:
                f.write(
                    "cmake_minimum_required(VERSION 3.12)\n"
                    "project(glm VERSION 0.9.9.8 LANGUAGES NONE)\n"
                    "add_library(glm INTERFACE)\n"
                    "add_library(glm::glm ALIAS glm)\n"
                    "target_include_directories(glm INTERFACE"
                    ' "${CMAKE_CURRENT_SOURCE_DIR}")\n'
                    "target_compile_features(glm INTERFACE cxx_std_14)\n"
                )
            cleaned.append("populated GLM from nix package")
        else:
            cleaned.append("cleared broken GLM fetch (GLM_INCLUDE_DIR not set)")

    if cleaned:
        print(f"  [clean_build] {'; '.join(cleaned)}.")
