from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from env_types import Observation


R_CORRECT_BLOCK  =  5.0
R_COMPLETION     = 50.0
R_AIM_STEP       =  0.05   # potencjał: bonus za ZDOBYCIE celu, nie za jego trzymanie (nie da się farmić)
R_PROXIMITY_MAX  =  0.15

P_TIME           = -0.005
P_BAD_PITCH      = -0.05   # per step when pitch < threshold; must exceed ent_coef*log(3)≈0.022
P_WANDERING      = -0.02
P_OUT_OF_BOUNDS  = -2.0
P_REDUNDANT      = -0.5
P_FALL           = -50.0
P_BELOW_SCAFFOLD = -0.05   # per step gdy agent jest poniżej poziomu scaffoldu (y < y_min-1)
P_IN_STRUCTURE   = -0.05   # per step gdy agent jest wewnątrz bbox struktury

BAD_PITCH_THRESHOLD  = -40.0   # 0°=horizontal, -90°=straight up
FALL_Y_THRESHOLD     = -80.0
WANDERING_MARGIN     =  8.0
MAX_WANDER_EXCESS    = 15.0
PROXIMITY_SCALE      =  6.0
COMPLETION_THRESHOLD =  0.99


@dataclass
class EpisodeState:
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


_BUILD_NEIGHBORS = ((0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))


def compute_build_order(target: "StructureTarget") -> list[tuple[int, int, int]]:
    """Kolejność stawiania od dołu: każdy blok ma w momencie budowy sąsiada,
    który już istnieje (scaffold pod warstwą y_min lub wcześniej postawiony blok),
    więc zawsze jest o co oprzeć stawiany blok."""
    built: set[tuple[int, int, int]] = set()
    ordered: list[tuple[int, int, int]] = []
    y_min = target.y_min

    def supported(c: tuple[int, int, int]) -> bool:
        x, y, z = c
        if y == y_min:                      # scaffold (y_min-1) pokrywa cały obrys
            return True
        return any((x + dx, y + dy, z + dz) in built for dx, dy, dz in _BUILD_NEIGHBORS)

    remaining = set(target.id_map.keys())
    while remaining:
        wave = sorted((c for c in remaining if supported(c)), key=lambda c: (c[1], c[0], c[2]))
        if not wave:                        # bloki wiszące — dorzuć resztę deterministycznie
            wave = sorted(remaining, key=lambda c: (c[1], c[0], c[2]))
        for c in wave:
            ordered.append(c)
            built.add(c)
            remaining.discard(c)
    return ordered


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
        "completion":     0.0,
        "proximity":      0.0,
        "aim":            0.0,
        "out_of_bounds":  0.0,
        "redundant":      0.0,
        "wandering":      0.0,
        "bad_pitch":      0.0,
        "below_scaffold": 0.0,
        "in_structure":   0.0,
        "time":           0.0,
        "fall":           0.0,
    }

    info["time"] = P_TIME

    if obs.position.y < FALL_Y_THRESHOLD:
        info["fall"] = P_FALL

    if obs.position.y < target.y_min - 1:
        info["below_scaffold"] = P_BELOW_SCAFFOLD

    pos = obs.position
    inside = _inside_bbox(pos, target)
    if inside:
        info["in_structure"] = P_IN_STRUCTURE

    _, prev_near_dist = _nearest_unbuilt(prev_obs, target, placed_blocks)

    for coord, _ in _detect_placements(obs, prev_obs):
        if coord in placed_blocks:
            info["redundant"] += P_REDUNDANT
        elif coord not in target.id_map:
            info["out_of_bounds"] += P_OUT_OF_BOUNDS
        else:
            info["correct_block"] += R_CORRECT_BLOCK
            placed_blocks.add(coord)
            if any_placed_blocks is not None:
                any_placed_blocks.add(coord)

    if len(placed_blocks) >= math.ceil(COMPLETION_THRESHOLD * target.total):
        info["completion"] = R_COMPLETION

    # Nagroda za celowanie jako POTENCJAŁ (różnica), nie poziom: +R_AIM_STEP w
    # kroku zdobycia celu, -R_AIM_STEP w kroku utraty, 0 gdy trzymasz kamerę
    # nieruchomo. Dzięki temu agent nie farmi punktów samym celowaniem — żeby
    # zarobić więcej, musi postawić blok.
    tbp = obs.target_block_pos
    curr_aim = 1.0 if (not inside and tbp is not None and
                       _is_crosshair_adjacent_to_unbuilt(tbp, target, placed_blocks)) else 0.0
    prev_tbp = prev_obs.target_block_pos
    prev_aim = 1.0 if (not _inside_bbox(prev_obs.position, target) and prev_tbp is not None and
                       _is_crosshair_adjacent_to_unbuilt(prev_tbp, target, placed_blocks)) else 0.0
    info["aim"] = R_AIM_STEP * (curr_aim - prev_aim)

    next_coord, next_dist = _nearest_unbuilt(obs, target, placed_blocks)
    prev_phi = PROXIMITY_SCALE / (PROXIMITY_SCALE + prev_near_dist) if prev_near_dist < float("inf") else 0.0
    curr_phi = PROXIMITY_SCALE / (PROXIMITY_SCALE + next_dist) if next_coord is not None else 0.0
    info["proximity"] = R_PROXIMITY_MAX * (curr_phi - prev_phi)

    excess_dist = max(0.0, _dist_to_bbox(obs.position, target) - WANDERING_MARGIN)
    if excess_dist > 0.0:
        info["wandering"] = P_WANDERING * min(excess_dist, MAX_WANDER_EXCESS)

    pitch = obs.position.pitch
    if pitch < BAD_PITCH_THRESHOLD:
        fraction = (BAD_PITCH_THRESHOLD - pitch) / (90.0 + BAD_PITCH_THRESHOLD)
        info["bad_pitch"] = P_BAD_PITCH * min(fraction, 1.0)

    return sum(info.values()), info


def is_terminal(
    obs: "Observation",
    placed_blocks: set[Coord],
    target: StructureTarget,
) -> bool:
    if len(placed_blocks) >= math.ceil(COMPLETION_THRESHOLD * target.total):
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
                bkey = _tk_to_id(str(grid[dx, dy, dz]))
                result[(px + dx - 1, py + dy - 1, pz + dz - 1)] = bkey
    return result


def _detect_placements(
    obs: "Observation",
    prev_obs: "Observation",
) -> list[tuple[Coord, str]]:
    prev_world = _surrounding_world(prev_obs)
    curr_world = _surrounding_world(obs)
    AIR = "minecraft:air"
    return [
        (coord, curr_world[coord])
        for coord in set(prev_world) & set(curr_world)
        if prev_world[coord] == AIR and curr_world[coord] != AIR
    ]


def _is_crosshair_adjacent_to_unbuilt(
    crosshair_pos: Coord,
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> bool:
    cx, cy, cz = crosshair_pos
    for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
        nb = (cx + dx, cy + dy, cz + dz)
        if nb in target.id_map and nb not in placed_blocks:
            return True
    return False


def _nearest_unbuilt(
    obs: "Observation",
    target: StructureTarget,
    placed_blocks: set[Coord],
) -> tuple[Coord | None, float]:
    if len(placed_blocks) >= math.ceil(COMPLETION_THRESHOLD * target.total):
        return None, float("inf")

    player = np.array([obs.position.x, obs.position.y, obs.position.z], dtype=np.float32)
    all_coords = target.coords

    if placed_blocks:
        placed_arr = np.array(list(placed_blocks), dtype=np.float32)
        is_placed = np.all(
            all_coords[:, None, :] == placed_arr[None, :, :], axis=2
        ).any(axis=1)
    else:
        is_placed = np.zeros(len(all_coords), dtype=bool)

    unbuilt = all_coords[~is_placed]
    if len(unbuilt) == 0:
        return None, float("inf")

    dists = np.linalg.norm(unbuilt - player, axis=1)
    idx   = int(np.argmin(dists))
    coord = (int(unbuilt[idx, 0]), int(unbuilt[idx, 1]), int(unbuilt[idx, 2]))
    return coord, float(dists[idx])


def _dist_to_bbox(position, target: StructureTarget) -> float:
    x, y, z = position.x, position.y, position.z
    dx = max(0.0, target.x_min - x, x - target.x_max)
    dy = max(0.0, target.y_min - y, y - target.y_max)
    dz = max(0.0, target.z_min - z, z - target.z_max)
    return math.sqrt(dx*dx + dy*dy + dz*dz)


def _inside_bbox(position, target: StructureTarget) -> bool:
    return (target.x_min <= position.x <= target.x_max and
            target.y_min <= position.y <= target.y_max and
            target.z_min <= position.z <= target.z_max)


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


