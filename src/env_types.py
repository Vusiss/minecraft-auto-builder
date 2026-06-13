from __future__ import annotations

from dataclasses import dataclass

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
    velocity: Velocity
    pov: np.ndarray
