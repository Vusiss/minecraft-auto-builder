from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from inventory import Inventory
from viewer import Viewer


# ─── Observation data classes ─────────────────────────────────────────────────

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
    surrounding_blocks: np.ndarray   # shape (3, 3, 3) — block names or IDs
    target_block: str | None         # raycast_result.target_block, None if not targeting
    inventory: list[dict]            # [{"slot": int, "id": str, "count": int}, ...]
    height_info: dict                # {"floor_y": int, "height_above_ground": float}
    is_on_ground: bool
    velocity: Velocity
    block_collisions: list[str]
    pov: np.ndarray                  # RGB frame (H, W, 3) uint8


# ─── Reward spec ──────────────────────────────────────────────────────────────

@dataclass
class RewardSpec:
    block_placed: float = 1.0
    block_broken: float = 0.0
    step_penalty: float = -0.01
    fall_off_world: float = -10.0
    custom: Callable[[Observation, Observation], float] | None = None


# ─── Action spec ──────────────────────────────────────────────────────────────

@dataclass
class ActionSpec:
    movement: bool = True    # forward / back / left / right / jump / sneak / sprint
    camera: bool = True      # yaw and pitch delta
    attack: bool = True      # break blocks
    use: bool = True         # place blocks / interact
    hotbar: bool = True      # select hotbar slot 0–8
    drop: bool = False       # drop held item


# ─── Environment ──────────────────────────────────────────────────────────────

class MinecraftEnv:
    def __init__(
        self,
        inventory: Inventory | None = None,
        viewer: bool = False,
        reward_spec: RewardSpec | None = None,
        action_spec: ActionSpec | None = None,
        port: int = 8025,
        image_width: int = 320,
        image_height: int = 180,
        render_distance: int = 4,
        simulation_distance: int = 4,
        verbose: bool = False,
    ):
        self._inventory = inventory
        self._use_viewer = viewer
        self._reward_spec = reward_spec or RewardSpec()
        self._action_spec = action_spec or ActionSpec()
        self._port = port
        self._image_width = image_width
        self._image_height = image_height
        self._render_distance = render_distance
        self._simulation_distance = simulation_distance
        self._verbose = verbose

        self._env = None
        self._viewer: Viewer | None = None
        self._prev_obs: Observation | None = None

        self._build_env()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _build_env(self) -> None:
        import craftground
        from craftground import InitialEnvironmentConfig
        from craftground.initial_environment_config import WorldType, GameMode, Difficulty

        config = InitialEnvironmentConfig(
            image_width=self._image_width,
            image_height=self._image_height,
            world_type=WorldType.SUPERFLAT,
            gamemode=GameMode.CREATIVE,
            difficulty=Difficulty.PEACEFUL,
            hud_hidden=not self._use_viewer,
            render_distance=self._render_distance,
            simulation_distance=self._simulation_distance,
        )

        self._env = craftground.make(
            initial_env_config=config,
            port=self._port,
            verbose=self._verbose,
            cleanup_world=False,
        )

        if self._use_viewer:
            self._viewer = Viewer(
                width=self._image_width,
                height=self._image_height,
                scale=3,
            )

    # ── Gym interface ─────────────────────────────────────────────────────────

    @property
    def action_space(self):
        return self._env.action_space

    @property
    def observation_space(self):
        return self._env.observation_space

    def reset(self) -> Observation:
        if self._inventory is not None:
            raw, _info = self._env.reset(options=self._inventory.reset_options())
        else:
            raw, _info = self._env.reset()

        obs = self._parse_obs(raw)
        self._prev_obs = obs
        return obs

    def step(self, action) -> tuple[Observation, float, bool, bool, dict]:
        raw, _raw_reward, done, truncated, info = self._env.step(action)
        obs = self._parse_obs(raw)
        reward = self._compute_reward(self._prev_obs, obs)

        if self._use_viewer and self._viewer is not None:
            still_open = self._viewer.show(obs.pov)
            if not still_open:
                done = True

        self._prev_obs = obs
        return obs, reward, done, truncated, info

    def no_op(self) -> Any:
        try:
            from craftground.environment.action_space import no_op, no_op_v2
            import gymnasium
            if isinstance(self._env.action_space, gymnasium.spaces.Dict):
                return no_op_v2()
            return no_op()
        except Exception:
            return self._env.action_space.sample()

    def make_action(self, **kwargs) -> Any:
        action = self.no_op()
        if isinstance(action, dict):
            for key, value in kwargs.items():
                if key in action:
                    action[key] = value
        return action

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
        if self._env is not None:
            self._env.close()

    def __enter__(self) -> MinecraftEnv:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ── Reward ────────────────────────────────────────────────────────────────

    def _compute_reward(self, prev: Observation | None, curr: Observation) -> float:
        if prev is None:
            return 0.0

        spec = self._reward_spec
        reward = spec.step_penalty

        if curr.position.y < -10:
            reward += spec.fall_off_world

        if spec.custom is not None:
            reward += spec.custom(prev, curr)

        return reward

    # ── Observation parsing ───────────────────────────────────────────────────

    def _parse_obs(self, raw) -> Observation:
        pov = self._extract_pov(raw)

        if isinstance(raw, dict):
            position        = self._parse_position_dict(raw)
            surrounding     = self._parse_surrounding_dict(raw)
            target          = self._parse_target_dict(raw)
            inventory       = self._parse_inventory_dict(raw)
            height_info     = self._parse_height_dict(raw)
            is_on_ground    = bool(raw.get("is_on_ground", True))
            velocity        = self._parse_velocity_dict(raw)
            collisions      = self._parse_collisions_dict(raw)
        elif hasattr(raw, "DESCRIPTOR"):
            position        = self._parse_position_proto(raw)
            surrounding     = self._parse_surrounding_proto(raw)
            target          = self._parse_target_proto(raw)
            inventory       = self._parse_inventory_proto(raw)
            height_info     = {}
            is_on_ground    = bool(getattr(raw, "is_on_ground", True))
            velocity        = self._parse_velocity_proto(raw)
            collisions      = []
        else:
            position        = Position()
            surrounding     = np.full((3, 3, 3), "air", dtype=object)
            target          = None
            inventory       = []
            height_info     = {"floor_y": 0, "height_above_ground": 0.0}
            is_on_ground    = True
            velocity        = Velocity()
            collisions      = []

        return Observation(
            position=position,
            surrounding_blocks=surrounding,
            target_block=target,
            inventory=inventory,
            height_info=height_info,
            is_on_ground=is_on_ground,
            velocity=velocity,
            block_collisions=collisions,
            pov=pov,
        )

    def _extract_pov(self, raw) -> np.ndarray:
        blank = np.zeros((self._image_height, self._image_width, 3), dtype=np.uint8)
        if isinstance(raw, dict):
            for key in ("pov", "rgb", "image"):
                if key in raw:
                    try:
                        return np.asarray(raw[key], dtype=np.uint8)
                    except Exception:
                        pass
        elif hasattr(raw, "image"):
            try:
                arr = np.frombuffer(raw.image, dtype=np.uint8)
                return arr.reshape(self._image_height, self._image_width, 3)
            except Exception:
                pass
        return blank

    def _parse_position_dict(self, raw: dict) -> Position:
        stats = raw.get("location_stats", raw.get("position", {}))
        src = stats if isinstance(stats, dict) else {}
        return Position(
            x=float(src.get("x", 0)),
            y=float(src.get("y", 0)),
            z=float(src.get("z", 0)),
            yaw=float(src.get("yaw", 0)),
            pitch=float(src.get("pitch", 0)),
        )

    def _parse_position_proto(self, raw) -> Position:
        for attr in ("location_stats", "position"):
            src = getattr(raw, attr, None)
            if src is not None:
                return Position(
                    x=float(getattr(src, "x", 0)),
                    y=float(getattr(src, "y", 0)),
                    z=float(getattr(src, "z", 0)),
                    yaw=float(getattr(src, "yaw", 0)),
                    pitch=float(getattr(src, "pitch", 0)),
                )
        return Position()

    def _parse_surrounding_dict(self, raw: dict) -> np.ndarray:
        data = raw.get("surrounding_blocks", raw.get("surroundings"))
        if data is not None:
            try:
                arr = np.asarray(data)
                return arr.reshape(3, 3, 3)
            except Exception:
                pass
        return np.full((3, 3, 3), "air", dtype=object)

    def _parse_surrounding_proto(self, raw) -> np.ndarray:
        for attr in ("surrounding_blocks", "surroundings"):
            data = getattr(raw, attr, None)
            if data is not None:
                try:
                    return np.asarray(list(data)).reshape(3, 3, 3)
                except Exception:
                    pass
        return np.full((3, 3, 3), "air", dtype=object)

    def _parse_target_dict(self, raw: dict) -> str | None:
        rc = raw.get("raycast_result", raw.get("raycast", {}))
        src = rc if isinstance(rc, dict) else {}
        block = src.get("target_block", src.get("block"))
        return str(block) if block is not None else None

    def _parse_target_proto(self, raw) -> str | None:
        for attr in ("raycast_result", "raycast"):
            rc = getattr(raw, attr, None)
            if rc is not None:
                block = getattr(rc, "target_block", None)
                if block:
                    return str(block)
        return None

    def _parse_inventory_dict(self, raw: dict) -> list[dict]:
        entries = raw.get("inventory", [])
        result = []
        for item in entries:
            if isinstance(item, dict):
                result.append({
                    "slot":  item.get("slot", 0),
                    "id":    item.get("id", item.get("item", "")),
                    "count": item.get("count", 0),
                })
            elif hasattr(item, "slot"):
                result.append({
                    "slot":  getattr(item, "slot", 0),
                    "id":    getattr(item, "id", ""),
                    "count": getattr(item, "count", 0),
                })
        return result

    def _parse_inventory_proto(self, raw) -> list[dict]:
        entries = getattr(raw, "inventory", [])
        return [
            {
                "slot":  getattr(item, "slot", 0),
                "id":    getattr(item, "id", ""),
                "count": getattr(item, "count", 0),
            }
            for item in entries
        ]

    def _parse_height_dict(self, raw: dict) -> dict:
        data = raw.get("height_info", raw.get("terrain", {}))
        src = data if isinstance(data, dict) else {}
        return {
            "floor_y":              src.get("floor_y", 0),
            "height_above_ground":  src.get("height_above_ground", 0.0),
        }

    def _parse_velocity_dict(self, raw: dict) -> Velocity:
        vel = raw.get("velocity", {})
        if isinstance(vel, dict):
            return Velocity(
                x=float(vel.get("x", 0)),
                y=float(vel.get("y", 0)),
                z=float(vel.get("z", 0)),
            )
        if "velocity_x" in raw:
            return Velocity(
                x=float(raw.get("velocity_x", 0)),
                y=float(raw.get("velocity_y", 0)),
                z=float(raw.get("velocity_z", 0)),
            )
        return Velocity()

    def _parse_velocity_proto(self, raw) -> Velocity:
        vel = getattr(raw, "velocity", None)
        if vel is not None:
            return Velocity(
                x=float(getattr(vel, "x", 0)),
                y=float(getattr(vel, "y", 0)),
                z=float(getattr(vel, "z", 0)),
            )
        return Velocity()

    def _parse_collisions_dict(self, raw: dict) -> list[str]:
        data = raw.get("block_collisions", raw.get("collisions", []))
        return [str(b) for b in data] if isinstance(data, (list, tuple)) else []
