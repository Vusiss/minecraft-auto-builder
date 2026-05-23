from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from env_types import Observation


R_CORRECT_BLOCK   =  5.0
R_COMPLETION      = 50.0
R_PROXIMITY_MAX   =  0.10
R_ORIENTATION_MAX =  0.05

P_WRONG_BLOCK     = -2.0
P_WASTED          = -1.0
P_REDUNDANT       = -0.5
P_WANDERING       = -0.02
P_TIME            = -0.005
P_FALL            = -10.0

FALL_Y_THRESHOLD  = -80.0
WANDERING_MARGIN  =  8.0
PROXIMITY_SCALE   =  6.0


@dataclass(frozen=True)
class StructureTarget:
    id_map: dict[tuple[int, int, int], str]
    coords: np.ndarray
    x_min: int
    y_min: int
    z_min: int
    x_max: int
    y_max: int
    z_max: int

    @property
    def total(self) -> int:
        return len(self.id_map)

    @property
    def bbox(self) -> tuple[int, int, int, int, int, int]:
        return (self.x_min, self.y_min, self.z_min,
                self.x_max, self.y_max, self.z_max)


def prepare_target(df: "pd.DataFrame") -> StructureTarget:
    from item_registry import normalize_block_name, name_to_id

    id_map: dict[tuple[int, int, int], str] = {}
    xs, ys, zs = [], [], []

    for row in df.itertuples(index=False):
        coord = (int(row.x), int(row.y), int(row.z))
        try:
            block_id = name_to_id(normalize_block_name(str(row.mat)))
        except Exception:
            block_id = "minecraft:stone"
        id_map[coord] = block_id
        xs.append(float(row.x))
        ys.append(float(row.y))
        zs.append(float(row.z))

    coords = np.column_stack([xs, ys, zs]).astype(np.float32)

    return StructureTarget(
        id_map=id_map,
        coords=coords,
        x_min=int(df["x"].min()),
        y_min=int(df["y"].min()),
        z_min=int(df["z"].min()),
        x_max=int(df["x"].max()),
        y_max=int(df["y"].max()),
        z_max=int(df["z"].max()),
    )


Coord = tuple[int, int, int]


def compute_reward(
    obs: "Observation",
    prev_obs: "Observation",
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> tuple[float, dict]:
    info: dict[str, float] = {
        "correct_block":   0.0,
        "completion":      0.0,
        "proximity":       0.0,
        "orientation":     0.0,
        "wrong_block":     0.0,
        "wasted":          0.0,
        "redundant":       0.0,
        "wandering":       0.0,
        "time":            0.0,
        "fall":            0.0,
    }

    info["time"] = P_TIME

    if obs.position.y < FALL_Y_THRESHOLD:
        info["fall"] = P_FALL

    new_placements = _detect_placements(obs, prev_obs)

    for coord, block_id in new_placements:
        if coord in placed_blocks:
            info["redundant"] += P_REDUNDANT
            continue

        if coord not in target.id_map:
            info["wasted"] += P_WASTED
            continue

        expected = _base_id(target.id_map[coord])
        actual   = _base_id(block_id)

        if actual == expected:
            info["correct_block"] += R_CORRECT_BLOCK
            placed_blocks.add(coord)
        else:
            info["wrong_block"] += P_WRONG_BLOCK

    if len(placed_blocks) == target.total:
        info["completion"] = R_COMPLETION

    next_coord, next_dist = _nearest_unbuilt(obs, target, placed_blocks)

    if next_coord is not None:
        info["proximity"] = R_PROXIMITY_MAX * (
            PROXIMITY_SCALE / (PROXIMITY_SCALE + next_dist)
        )
        cos_sim = _orientation_cosine(obs, next_coord)
        info["orientation"] = R_ORIENTATION_MAX * max(0.0, cos_sim)

    dist_to_bbox = _dist_to_bbox(obs.position, target)
    excess = max(0.0, dist_to_bbox - WANDERING_MARGIN)
    if excess > 0.0:
        info["wandering"] = P_WANDERING * excess

    total = sum(info.values())
    return total, info


def is_terminal(
    obs: "Observation",
    placed_blocks: set[Coord],
    target: StructureTarget,
    max_steps: int,
    step: int,
) -> bool:
    if len(placed_blocks) == target.total:
        return True
    if obs.position.y < FALL_Y_THRESHOLD:
        return True
    if step >= max_steps:
        return True
    return False


def _player_block_pos(obs: "Observation") -> Coord:
    return (
        math.floor(obs.position.x),
        math.floor(obs.position.y),
        math.floor(obs.position.z),
    )


def _surrounding_world(obs: "Observation") -> dict[Coord, str]:
    px, py, pz = _player_block_pos(obs)
    result: dict[Coord, str] = {}
    grid = obs.surrounding_blocks

    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                raw  = str(grid[dx, dy, dz])
                bkey = _tk_to_id(raw)
                wx   = px + (dx - 1)
                wy   = py + (dy - 1)
                wz   = pz + (dz - 1)
                result[(wx, wy, wz)] = bkey
    return result


def _detect_placements(
    obs: "Observation",
    prev_obs: "Observation",
) -> list[tuple[Coord, str]]:
    prev_world = _surrounding_world(prev_obs)
    curr_world = _surrounding_world(obs)

    placements: list[tuple[Coord, str]] = []
    AIR = "minecraft:air"

    for coord, block_id in curr_world.items():
        if block_id == AIR:
            continue
        prev_block = prev_world.get(coord, AIR)
        if prev_block == AIR:
            placements.append((coord, block_id))

    return placements


def _nearest_unbuilt(
    obs: "Observation",
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> tuple[Coord | None, float]:
    if len(placed_blocks) == target.total:
        return None, float("inf")

    player = np.array(
        [obs.position.x, obs.position.y, obs.position.z], dtype=np.float32
    )

    all_coords = target.coords
    if placed_blocks:
        placed_arr = np.array(list(placed_blocks), dtype=np.float32)
        matches = np.all(
            all_coords[:, None, :] == placed_arr[None, :, :], axis=2
        )
        is_placed = matches.any(axis=1)
    else:
        is_placed = np.zeros(len(all_coords), dtype=bool)

    unbuilt_coords = all_coords[~is_placed]
    if len(unbuilt_coords) == 0:
        return None, float("inf")

    diffs  = unbuilt_coords - player
    dists  = np.linalg.norm(diffs, axis=1)
    idx    = int(np.argmin(dists))
    coord  = (
        int(unbuilt_coords[idx, 0]),
        int(unbuilt_coords[idx, 1]),
        int(unbuilt_coords[idx, 2]),
    )
    return coord, float(dists[idx])


def _look_vector(obs: "Observation") -> np.ndarray:
    yaw   = math.radians(obs.position.yaw)
    pitch = math.radians(obs.position.pitch)
    cos_p = math.cos(pitch)
    return np.array([
        -math.sin(yaw) * cos_p,
        -math.sin(pitch),
         math.cos(yaw) * cos_p,
    ], dtype=np.float64)


def _orientation_cosine(obs: "Observation", target_coord: Coord) -> float:
    dx = target_coord[0] - obs.position.x
    dy = target_coord[1] - obs.position.y
    dz = target_coord[2] - obs.position.z
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-6:
        return 0.0
    to_target = np.array([dx / dist, dy / dist, dz / dist])
    look      = _look_vector(obs)
    return float(np.dot(look, to_target))


def _dist_to_bbox(position, target: StructureTarget) -> float:
    x, y, z = position.x, position.y, position.z
    dx = max(0.0, target.x_min - x, x - target.x_max)
    dy = max(0.0, target.y_min - y, y - target.y_max)
    dz = max(0.0, target.z_min - z, z - target.z_max)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _tk_to_id(tk: str) -> str:
    if not tk or tk == "air":
        return "minecraft:air"
    if tk.startswith("block."):
        rest = tk[len("block."):]
        ns, _, name = rest.partition(".")
        return f"{ns}:{name}"
    if ":" in tk:
        return tk.lower()
    return f"minecraft:{tk}"


def _base_id(block_id: str) -> str:
    return block_id.partition("[")[0].lower()
