from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from env_types import Observation


R_CORRECT_BLOCK  =  5.0   # właściwy blok na właściwej pozycji
R_ANY_BLOCK      =  1.0   # dowolny blok na pozycji z budowli (zły typ)
R_COMPLETION     = 50.0
R_AIM_STEP       =  0.05  # nagroda za każdy krok gdy crosshair sąsiaduje z docelowym
R_PROXIMITY_MAX  =  0.15  # maks. delta potencjału zbliżania
R_CLEAR_TARGET   =  1.0   # usunięcie złego bloku z pozycji docelowej

P_WRONG_BLOCK    = -1.0   # zły typ bloku na dobrej pozycji (razem z R_ANY_BLOCK)
P_OUT_OF_BOUNDS  = -2.0   # blok poza obszarem budowli
P_REDUNDANT      = -0.5   # blok na zajętej już pozycji
P_WANDERING      = -0.02  # kara per krok × excess_distance
P_TIME           = -0.005
P_FALL           = -50.0
P_BREAK_CORRECT  = -5.0   # zburzenie poprawnie postawionego bloku
P_BREAK_FLOOR    = -2.0   # zburzenie bloku poniżej y_min (scaffold/ziemia)
P_BREAK_OTHER    = -0.1   # zburzenie bloku poza budowlą

FALL_Y_THRESHOLD   = -80.0
WANDERING_MARGIN   =  8.0
PROXIMITY_SCALE    =  6.0
MAX_WANDER_EXCESS  = 15.0
COMPLETION_THRESHOLD = 0.99
P_CAMERA_SPIN      = -0.001  # per degree of camera rotation per step


@dataclass
class EpisodeState:
    """Mutable per-episode counters."""
    max_progress: float = 0.0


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
    layer_coords: dict  # y -> frozenset of (x, y, z)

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

    raw_layers: dict[int, set] = {}
    for coord in id_map:
        y = coord[1]
        raw_layers.setdefault(y, set()).add(coord)
    layer_coords = {y: frozenset(s) for y, s in raw_layers.items()}

    return StructureTarget(
        id_map=id_map,
        coords=coords,
        x_min=int(df["x"].min()),
        y_min=int(df["y"].min()),
        z_min=int(df["z"].min()),
        x_max=int(df["x"].max()),
        y_max=int(df["y"].max()),
        z_max=int(df["z"].max()),
        layer_coords=layer_coords,
    )


Coord = tuple[int, int, int]


def compute_reward(
    obs: "Observation",
    prev_obs: "Observation",
    target: StructureTarget,
    placed_blocks: set[Coord],
    any_placed_blocks: set[Coord] | None = None,
) -> tuple[float, dict]:
    info: dict[str, float] = {
        "correct_block":  0.0,
        "any_block":      0.0,
        "completion":     0.0,
        "proximity":      0.0,
        "aim":            0.0,
        "wrong_block":    0.0,
        "out_of_bounds":  0.0,
        "redundant":      0.0,
        "wandering":      0.0,
        "camera":         0.0,
        "time":           0.0,
        "fall":           0.0,
        "break_correct":  0.0,
        "break_wrong":    0.0,
        "break_floor":    0.0,
        "break_other":    0.0,
    }

    info["time"] = P_TIME

    if obs.position.y < FALL_Y_THRESHOLD:
        info["fall"] = P_FALL

    # Snapshot proximity potential BEFORE placements.
    _, prev_near_dist = _nearest_unbuilt(prev_obs, target, placed_blocks)

    new_placements = _detect_placements(obs, prev_obs)
    for coord, block_id in new_placements:
        if coord in placed_blocks:
            info["redundant"] += P_REDUNDANT
            continue

        if coord not in target.id_map:
            info["out_of_bounds"] += P_OUT_OF_BOUNDS
            continue

        expected = _base_id(target.id_map[coord])
        actual   = _base_id(block_id)

        if actual == expected:
            info["correct_block"] += R_CORRECT_BLOCK
            placed_blocks.add(coord)
            if any_placed_blocks is not None:
                any_placed_blocks.add(coord)
        else:
            # Trafił w dobrą pozycję ale zły materiał.
            info["any_block"]   += R_ANY_BLOCK
            info["wrong_block"] += P_WRONG_BLOCK
            if any_placed_blocks is not None:
                any_placed_blocks.add(coord)

    for coord, _ in _detect_removals(obs, prev_obs):
        if any_placed_blocks is not None:
            any_placed_blocks.discard(coord)
        if coord in placed_blocks:
            placed_blocks.discard(coord)
            info["break_correct"] += P_BREAK_CORRECT
        elif coord in target.id_map:
            info["break_wrong"] += R_CLEAR_TARGET
        elif coord[1] < target.y_min:
            info["break_floor"] += P_BREAK_FLOOR
        else:
            info["break_other"] += P_BREAK_OTHER

    n_placed  = len(placed_blocks)
    n_total   = target.total
    threshold = math.ceil(COMPLETION_THRESHOLD * n_total)
    if n_placed >= threshold:
        info["completion"] = R_COMPLETION

    # Per-step aim reward: crosshair sąsiaduje z niezbudowanym blokiem docelowym.
    tbp = obs.target_block_pos
    if tbp is not None and _is_crosshair_adjacent_to_unbuilt(tbp, target, placed_blocks):
        info["aim"] = R_AIM_STEP

    # Potential-based proximity shaping (delta phi).
    next_coord, next_dist = _nearest_unbuilt(obs, target, placed_blocks)
    prev_phi = PROXIMITY_SCALE / (PROXIMITY_SCALE + prev_near_dist) if prev_near_dist < float("inf") else 0.0
    curr_phi = PROXIMITY_SCALE / (PROXIMITY_SCALE + next_dist) if next_coord is not None else 0.0
    info["proximity"] = R_PROXIMITY_MAX * (curr_phi - prev_phi)

    dist_to_bbox = _dist_to_bbox(obs.position, target)
    excess = max(0.0, dist_to_bbox - WANDERING_MARGIN)
    if excess > 0.0:
        info["wandering"] = P_WANDERING * min(excess, MAX_WANDER_EXCESS)

    # Camera spin penalty — penalises random spinning / drifting upward.
    dpitch = obs.position.pitch - prev_obs.position.pitch
    dyaw   = obs.position.yaw   - prev_obs.position.yaw
    dyaw   = (dyaw + 180.0) % 360.0 - 180.0   # unwrap yaw to [-180, 180]
    cam_delta = abs(dpitch) + abs(dyaw)
    if cam_delta > 0.5:
        info["camera"] = P_CAMERA_SPIN * cam_delta

    total = sum(info.values())
    return total, info


def is_terminal(
    obs: "Observation",
    placed_blocks: set[Coord],
    target: StructureTarget,
) -> bool:
    threshold = math.ceil(COMPLETION_THRESHOLD * target.total)
    if len(placed_blocks) >= threshold:
        return True
    if obs.position.y < FALL_Y_THRESHOLD:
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

    for coord in set(prev_world.keys()) & set(curr_world.keys()):
        if prev_world[coord] == AIR and curr_world[coord] != AIR:
            placements.append((coord, curr_world[coord]))

    return placements


def _is_crosshair_adjacent_to_unbuilt(
    crosshair_pos: Coord,
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> bool:
    """True gdy crosshair jest na bloku sąsiadującym z niezbudowaną pozycją docelową,
    LUB gdy crosshair jest bezpośrednio na pozycji docelowej (nie powinno się zdarzyć
    bo to powietrze, ale dla pewności)."""
    cx, cy, cz = crosshair_pos
    # Sprawdź sąsiedztwo (Use postawi blok na powierzchni crosshair-bloku)
    for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
        nb = (cx + dx, cy + dy, cz + dz)
        if nb in target.id_map and nb not in placed_blocks:
            return True
    return False


def _detect_removals(
    obs: "Observation",
    prev_obs: "Observation",
) -> list[tuple[Coord, str]]:
    prev_world = _surrounding_world(prev_obs)
    curr_world = _surrounding_world(obs)

    removals: list[tuple[Coord, str]] = []
    AIR = "minecraft:air"

    for coord in set(prev_world.keys()) & set(curr_world.keys()):
        if prev_world[coord] != AIR and curr_world[coord] == AIR:
            removals.append((coord, prev_world[coord]))

    return removals


def _nearest_unbuilt(
    obs: "Observation",
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> tuple[Coord | None, float]:
    """Zwraca najbliższy niezbudowany blok docelowy i dystans 3D do niego."""
    if len(placed_blocks) >= math.ceil(COMPLETION_THRESHOLD * target.total):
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

    diffs = unbuilt_coords - player
    dists = np.linalg.norm(diffs, axis=1)
    idx   = int(np.argmin(dists))
    coord = (
        int(unbuilt_coords[idx, 0]),
        int(unbuilt_coords[idx, 1]),
        int(unbuilt_coords[idx, 2]),
    )
    return coord, float(dists[idx])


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
