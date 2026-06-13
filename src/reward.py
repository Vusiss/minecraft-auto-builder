from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

Coord = tuple[int, int, int]

_BUILD_NEIGHBORS = ((0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True)
class StructureTarget:
    id_map: dict[Coord, str]
    x_min: int
    y_min: int
    z_min: int
    x_max: int
    y_max: int
    z_max: int

    @property
    def total(self) -> int:
        return len(self.id_map)


def prepare_target(df: "pd.DataFrame") -> StructureTarget:
    from item_registry import normalize_block_name, name_to_id

    id_map: dict[Coord, str] = {}
    for row in df.itertuples(index=False):
        coord = (int(row.x), int(row.y), int(row.z))
        try:
            block_id = name_to_id(normalize_block_name(str(row.mat)))
        except Exception:
            block_id = "minecraft:stone"
        id_map[coord] = block_id

    return StructureTarget(
        id_map=id_map,
        x_min=int(df["x"].min()),
        y_min=int(df["y"].min()),
        z_min=int(df["z"].min()),
        x_max=int(df["x"].max()),
        y_max=int(df["y"].max()),
        z_max=int(df["z"].max()),
    )


def compute_build_order(target: StructureTarget) -> list[Coord]:
    built: set[Coord] = set()
    ordered: list[Coord] = []
    y_min = target.y_min

    def supported(c: Coord) -> bool:
        x, y, z = c
        if y == y_min:
            return True
        return any((x + dx, y + dy, z + dz) in built for dx, dy, dz in _BUILD_NEIGHBORS)

    remaining = set(target.id_map.keys())
    while remaining:
        wave = sorted((c for c in remaining if supported(c)), key=lambda c: (c[1], c[0], c[2]))
        if not wave:
            wave = sorted(remaining, key=lambda c: (c[1], c[0], c[2]))
        for c in wave:
            ordered.append(c)
            built.add(c)
            remaining.discard(c)
    return ordered


def _dist_to_bbox(position, target: StructureTarget) -> float:
    x, y, z = position.x, position.y, position.z
    dx = max(0.0, target.x_min - x, x - target.x_max)
    dy = max(0.0, target.y_min - y, y - target.y_max)
    dz = max(0.0, target.z_min - z, z - target.z_max)
    return math.sqrt(dx * dx + dy * dy + dz * dz)
