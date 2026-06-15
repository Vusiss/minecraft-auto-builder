from __future__ import annotations

import numpy as np

from env_types import Position, Velocity, Observation
from inventory import Inventory
from viewer import Viewer


class MinecraftEnv:
    def __init__(
        self,
        inventory: Inventory | None = None,
        viewer: bool = False,
        port: int = 8025,
        image_width: int = 320,
        image_height: int = 180,
        render_distance: int = 4,
        simulation_distance: int = 4,
        verbose: bool = False,
    ):
        self._inventory = inventory
        self._use_viewer = viewer
        self._port = port
        self._image_width = image_width
        self._image_height = image_height
        self._render_distance = render_distance
        self._simulation_distance = simulation_distance
        self._verbose = verbose

        self._env = None
        self._viewer: Viewer | None = None
        self._build_env()

    def _build_env(self) -> None:
        import craftground
        from craftground import InitialEnvironmentConfig
        from craftground.initial_environment_config import WorldType, GameMode, Difficulty
        from craftground.environment.action_space import ActionSpaceVersion

        config = InitialEnvironmentConfig(
            image_width=self._image_width,
            image_height=self._image_height,
            world_type=WorldType.SUPERFLAT,
            gamemode=GameMode.CREATIVE,
            difficulty=Difficulty.PEACEFUL,
            hud_hidden=not self._use_viewer,
            render_distance=self._render_distance,
            simulation_distance=self._simulation_distance,
            generate_structures=False,
            initial_extra_commands=[
                "gamemode creative @p",
                "difficulty peaceful",
                "gamerule doMobSpawning false",
                "gamerule mobGriefing false",
                "gamerule doWeatherCycle false",
                "weather clear",
            ],
        )
        self._env = craftground.make(
            initial_env_config=config,
            port=self._port,
            verbose=self._verbose,
            cleanup_world=True,
            action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
        )
        if self._use_viewer:
            self._viewer = Viewer(width=self._image_width, height=self._image_height, scale=3)

    def reset(self) -> Observation:
        raw, _ = self._env.reset()
        if self._inventory is not None:
            raw, *_ = self._inventory.apply_after_reset(self._env)
        self._env.add_commands(["data merge entity @p {abilities:{flying:1b,mayfly:1b}}"])
        return self.no_op_step()

    def add_commands(self, commands: list[str]) -> None:
        self._env.add_commands(commands)

    def _noop_action(self):
        from craftground.environment.action_space import no_op_v2, no_op
        import gymnasium
        if isinstance(self._env.action_space, gymnasium.spaces.Dict):
            return no_op_v2()
        return no_op()

    def no_op_step(self) -> Observation:
        raw, *_ = self._env.step(self._noop_action())
        return self._parse_obs(raw)

    def step(self, action) -> tuple[Observation, float, bool, bool, dict]:
        self._env.add_commands(["data merge entity @p {abilities:{flying:1b,mayfly:1b}}"])
        raw, _reward, done, truncated, info = self._env.step(action)
        obs = self._parse_obs(raw)
        if self._use_viewer and self._viewer is not None and not self._viewer.show(obs.pov):
            done = True
        return obs, 0.0, done, truncated, info

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
        if self._env is not None:
            self._env.close()

    def __enter__(self) -> "MinecraftEnv":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _blank_pov(self) -> np.ndarray:
        return np.zeros((self._image_height, self._image_width, 3), dtype=np.uint8)

    def _parse_obs(self, raw) -> Observation:
        if isinstance(raw, dict) and "full" in raw and hasattr(raw["full"], "DESCRIPTOR"):
            proto = raw["full"]
            pov = raw.get("pov") if isinstance(raw.get("pov"), np.ndarray) else \
                  raw.get("rgb") if isinstance(raw.get("rgb"), np.ndarray) else \
                  self._blank_pov()
        elif hasattr(raw, "DESCRIPTOR"):
            proto = raw
            pov = self._extract_pov_proto(raw)
        else:
            return Observation(position=Position(), velocity=Velocity(), pov=self._blank_pov())

        return Observation(
            position=self._parse_position_proto(proto),
            velocity=self._parse_velocity_proto(proto),
            pov=pov,
        )

    def _extract_pov_proto(self, proto) -> np.ndarray:
        try:
            arr = np.frombuffer(proto.image, dtype=np.uint8)
            return arr.reshape(self._image_height, self._image_width, 3)
        except Exception:
            return self._blank_pov()

    def _parse_position_proto(self, proto) -> Position:
        return Position(
            x=float(getattr(proto, "x", 0)),
            y=float(getattr(proto, "y", 0)),
            z=float(getattr(proto, "z", 0)),
            yaw=float(getattr(proto, "yaw", 0)),
            pitch=float(getattr(proto, "pitch", 0)),
        )

    def _parse_velocity_proto(self, proto) -> Velocity:
        return Velocity(
            x=float(getattr(proto, "velocity_x", 0)),
            y=float(getattr(proto, "velocity_y", 0)),
            z=float(getattr(proto, "velocity_z", 0)),
        )
