from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Position:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0


@dataclass
class Velocity:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Observation:
    position: Position
    surrounding_blocks: np.ndarray
    target_block: str | None
    target_block_pos: tuple[int, int, int] | None
    inventory: list[dict]
    held_item: str | None
    height_info: dict
    is_on_ground: bool
    velocity: Velocity
    block_collisions: list[str]
    pov: np.ndarray


@dataclass
class RewardSpec:
    block_placed: float = 1.0
    block_broken: float = 0.0
    step_penalty: float = -0.01
    fall_off_world: float = -10.0
    custom: Callable[[Observation, Observation], float] | None = None


@dataclass
class ActionSpec:
    movement: bool = True
    camera: bool = True
    attack: bool = True
    use: bool = True
    hotbar: bool = True
    drop: bool = False
    inventory: bool = False
