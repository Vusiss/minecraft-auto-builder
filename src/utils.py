from __future__ import annotations

from pathlib import Path

import numpy as np

from builds_dataset import MinecraftBuilds
from inventory import Inventory, ItemStack
from item_registry import normalize_block_name
from reward import StructureTarget, prepare_target

_MAX_INVENTORY_SLOTS = 36
_FLAT_WORLD_BASE_Y   = -60

# Jeden współdzielony dataset na proces — MinecraftBuilds() tworzona per
# wywołanie ładowała 16 MB parquetu od nowa dla każdej struktury w puli.
_DB: MinecraftBuilds | None = None


def _get_db() -> MinecraftBuilds:
    global _DB
    if _DB is None:
        _DB = MinecraftBuilds()
    return _DB


def _build_inventory(
    merged: dict[str, int], max_slots: int, verbose: bool
) -> Inventory:
    sorted_blocks = sorted(merged.items(), key=lambda x: x[1], reverse=True)

    if len(sorted_blocks) > max_slots:
        if verbose:
            print(f"  Too many types ({len(sorted_blocks)}), keeping {max_slots} most common.")
        sorted_blocks = sorted_blocks[:max_slots]

    if verbose:
        print(f"\n  Inventory ({len(sorted_blocks)} unique types):")
        for i, (name, qty) in enumerate(sorted_blocks):
            label = f"hotbar {i}" if i <= 8 else f"inv {i}"
            print(f"    [{label:>8}] {name:<42}  (×{qty} in build)")

    items = [
        ItemStack(name, count=64, slot=i)
        for i, (name, _) in enumerate(sorted_blocks)
    ]
    return Inventory(items)


def load_structure(
    structure: str,
    base_y: int = _FLAT_WORLD_BASE_Y,
    max_slots: int = _MAX_INVENTORY_SLOTS,
    verbose: bool = True,
) -> tuple[Inventory, StructureTarget]:
    db = _get_db()

    dims   = db.get_dimensions(structure)
    counts = db.get_block_counts(structure)

    if verbose:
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

    if skipped and verbose:
        print(f"  Skipped {skipped} corrupted entries.")

    inv = _build_inventory(merged, max_slots, verbose)

    df  = db.get_flat_world_table(structure, base_y=base_y)
    tgt = prepare_target(df)
    if verbose:
        print(
            f"\n  Target     : {tgt.total} blocks  "
            f"bbox x={tgt.x_min}..{tgt.x_max}  "
            f"y={tgt.y_min}..{tgt.y_max}  "
            f"z={tgt.z_min}..{tgt.z_max}"
        )

    return inv, tgt


def load_structure_from_file(
    path: str | Path,
    base_y: int = _FLAT_WORLD_BASE_Y,
    max_slots: int = _MAX_INVENTORY_SLOTS,
    verbose: bool = True,
) -> tuple[Inventory, StructureTarget]:
    """Ładuje DOWOLNY schemat z pliku CSV o kolumnach x,y,z,mat (format jak
    w datasecie; mat = nazwa bloku, np. „minecraft:stone" albo „Stone").
    Współrzędne są normalizowane do origin świata jak get_flat_world_table."""
    import pandas as pd

    p = Path(path)
    df = pd.read_csv(p)
    missing = {"x", "y", "z", "mat"} - set(df.columns)
    if missing:
        raise ValueError(
            f"Schemat {p}: brak kolumn {sorted(missing)} (wymagane: x,y,z,mat)"
        )
    if len(df) == 0:
        raise ValueError(f"Schemat {p} jest pusty")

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
            f"\n  Schemat    : {p}  ({tgt.total} blocks)  "
            f"bbox x={tgt.x_min}..{tgt.x_max}  "
            f"y={tgt.y_min}..{tgt.y_max}  "
            f"z={tgt.z_min}..{tgt.z_max}"
        )
    return inv, tgt


def resolve_structure(
    spec: str, verbose: bool = True
) -> tuple[Inventory, StructureTarget, str]:
    """Nazwa struktury z datasetu ALBO ścieżka do pliku .csv ze schematem.
    Zwraca (inventory, target, nazwa_wyświetlana)."""
    p = Path(spec)
    if spec.endswith(".csv") or p.is_file():
        inv, tgt = load_structure_from_file(spec, verbose=verbose)
        return inv, tgt, p.stem
    inv, tgt = load_structure(spec, verbose=verbose)
    return inv, tgt, spec


def _unique_block_types(mats) -> int:
    """Liczba RÓŻNYCH typów bloków po normalizacji = liczba slotów ekwipunku
    (patrz _build_inventory). ≤9 ⇒ wszystko mieści się w hotbarze (sloty 0-8)."""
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
    """Deterministyczny (seed) dobór puli treningowej z datasetu: budowle na
    tyle małe, by dało się je ukończyć w epizodzie ~1000 kroków i przygotować
    jedną komendą fill, a na tyle różne, by polityka generalizowała. Filtr
    max_block_types=9 gwarantuje, że KAŻDA struktura w puli używa tylu typów
    bloków, ile mieści hotbar (sloty 0-8) — bez przepełnienia ekwipunku."""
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
        & (xs * (ys + 1) * zs <= 32_768)
    ]
    candidates = set(ok.index)
    if not candidates:
        raise ValueError("Żadna struktura w datasecie nie spełnia filtrów rozmiaru")

    # Filtr liczby typów bloków liczony TYLKO dla kandydatów po rozmiarze
    # (normalizacja całego datasetu byłaby droga). nunique na surowych mat
    # zawęża wstępnie (normalizacja może tylko scalać typy, nigdy dodawać).
    sub = df[df["structure"].isin(candidates)]
    raw_types = sub.groupby("structure")["mat"].nunique()
    # Dokładne sprawdzenie po normalizacji dla tych z raw nunique > limit.
    names = []
    mats_by_struct = sub.groupby("structure")["mat"].unique()
    for s in candidates:
        if raw_types[s] <= max_block_types:
            names.append(s)                       # już na pewno ≤ limit
        elif _unique_block_types(mats_by_struct[s]) <= max_block_types:
            names.append(s)                       # normalizacja scaliła do ≤ limit
    names.sort()
    if not names:
        raise ValueError(
            f"Żadna struktura nie spełnia filtrów (w tym ≤{max_block_types} typów bloków)"
        )
    if len(names) > n:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(names), size=n, replace=False)
        names = [names[i] for i in sorted(pick)]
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

    # ── socket files ──────────────────────────────────────────────────────────
    # Stale /tmp/minecraftrl_*.sock files from killed runs cause craftground to
    # skip all designated ports and make every env fall back to the SAME next
    # "free" port, so only one server starts successfully and the rest time out.
    removed_socks = 0
    for sock in glob.glob("/tmp/minecraftrl_*.sock"):
        try:
            os.unlink(sock)
            removed_socks += 1
        except OSError:
            pass
    if removed_socks:
        print(f"  [clean_saves] Removed {removed_socks} stale socket file(s).")

    # ── world saves ───────────────────────────────────────────────────────────
    if env_path is None:
        env_path = _craftground_env_path()
        if env_path is None:
            print("  [clean_saves] Cannot find env_path — skipping save cleanup.")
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


def clean_build_caches(env_path: str | None = None) -> None:
    """Remove build artifacts corrupted by interrupted (SIGINT) Gradle/cmake runs.

    Called at training startup to prevent failures on the next run after Ctrl-C.
    Safe to call every time — only removes entries that show signs of truncation.
    """
    import os
    import shutil

    if env_path is None:
        env_path = _craftground_env_path()
        if env_path is None:
            return

    cleaned: list[str] = []

    # Kotlin incremental cache — corrupts when the JVM is killed mid-write.
    # Symptom: zero-byte .tab / .kni files in the lookups directory.
    # We only remove *this* sub-directory; the rest of the Gradle build cache
    # (including compiled .class files and the cmake/native-lib artifacts) is
    # left intact so that cmake does NOT trigger a full C++ rebuild.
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

    # GLM cmake dependency ────────────────────────────────────────────────────
    # craftground fetches GLM via FetchContent (git clone from GitHub).
    # The nixos-cmake-toolchain.cmake sets FETCHCONTENT_FULLY_DISCONNECTED so
    # no clone is attempted, but _deps/glm-src must exist with a proper
    # CMakeLists.txt + headers so cmake can call add_subdirectory() on it.
    #
    # We rebuild glm-src from the nix GLM package whenever:
    #  • glm-src is missing entirely, OR
    #  • glm-src exists but lacks glm/glm.hpp (partial/failed clone) or
    #    lacks CMakeLists.txt (not yet populated by us).
    glm_src = os.path.join(env_path, "_deps", "glm-src")
    glm_sub = os.path.join(env_path, "_deps", "glm-subbuild")
    glm_nix = os.environ.get("GLM_INCLUDE_DIR", "")

    glm_ok = (
        os.path.isfile(os.path.join(glm_src, "glm", "glm.hpp"))
        and os.path.isfile(os.path.join(glm_src, "CMakeLists.txt"))
    )
    if not glm_ok:
        # Remove broken state (partial clone leaves orphan files that confuse cmake)
        shutil.rmtree(glm_src, ignore_errors=True)
        shutil.rmtree(glm_sub, ignore_errors=True)

        if glm_nix and os.path.isfile(os.path.join(glm_nix, "glm", "glm.hpp")):
            os.makedirs(glm_src, exist_ok=True)
            # Copy headers: cmake will see glm-src/glm/glm.hpp
            shutil.copytree(
                os.path.join(glm_nix, "glm"),
                os.path.join(glm_src, "glm"),
                dirs_exist_ok=True,
            )
            # Minimal CMakeLists.txt that defines the glm::glm interface target
            # craftground's native-lib links against.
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
            cleaned.append("cleared broken GLM fetch (GLM_INCLUDE_DIR not set — re-enter nix-shell)")

    if cleaned:
        print(f"  [clean_build] {'; '.join(cleaned)}.")
