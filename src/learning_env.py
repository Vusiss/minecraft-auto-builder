from __future__ import annotations

import math
from typing import Any

import numpy as np

from env_types import Position, Velocity, Observation, RewardSpec, ActionSpec
from inventory import Inventory
from viewer import Viewer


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
            request_raycast=True,
            requires_surrounding_blocks=True,
            requires_heightmap=True,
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
            self._viewer = Viewer(
                width=self._image_width,
                height=self._image_height,
                scale=3,
            )

    @property
    def action_space(self):
        return self._env.action_space

    @property
    def observation_space(self):
        return self._env.observation_space

    def reset(self) -> Observation:
        raw, _ = self._env.reset()

        if self._inventory is not None:
            raw, *_ = self._inventory.apply_after_reset(self._env)

        self._env.add_commands([
            "data merge entity @p {abilities:{flying:1b,mayfly:1b}}",
        ])
        from craftground.environment.action_space import no_op_v2, no_op
        import gymnasium
        if isinstance(self._env.action_space, gymnasium.spaces.Dict):
            raw, *_ = self._env.step(no_op_v2())
        else:
            raw, *_ = self._env.step(no_op())

        obs = self._parse_obs(raw)
        self._prev_obs = obs
        return obs

    def add_commands(self, commands: list[str]) -> None:
        """Queue Minecraft commands to be sent with the next step."""
        self._env.add_commands(commands)

    def no_op_step(self) -> "Observation":
        """Flush queued commands by stepping with a no-op action."""
        from craftground.environment.action_space import no_op_v2, no_op
        import gymnasium
        if isinstance(self._env.action_space, gymnasium.spaces.Dict):
            raw, *_ = self._env.step(no_op_v2())
        else:
            raw, *_ = self._env.step(no_op())
        obs = self._parse_obs(raw)
        self._prev_obs = obs
        return obs

    def step(self, action) -> tuple[Observation, float, bool, bool, dict]:
        # Re-send flying mode every tick so landing on ground cannot disable it.
        self._env.add_commands(["data merge entity @p {abilities:{flying:1b,mayfly:1b}}"])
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
        return self._apply_action_spec(action)

    def sample_action(self) -> Any:
        action = self._env.action_space.sample()
        return self._apply_action_spec(action)

    def _apply_action_spec(self, action: Any) -> Any:
        if not isinstance(action, dict):
            return action
        spec = self._action_spec
        if not spec.movement:
            for key in ("forward", "back", "left", "right", "jump", "sneak", "sprint"):
                if key in action:
                    action[key] = False
        if not spec.camera:
            if "camera" in action:
                action["camera"] = np.zeros(2, dtype=np.float32)
            for key in ("camera_pitch", "camera_yaw"):
                if key in action:
                    action[key] = 0.0
        if not spec.attack:
            if "attack" in action:
                action["attack"] = False
        if not spec.use:
            if "use" in action:
                action["use"] = False
        if not spec.hotbar:
            for i in range(1, 10):
                key = f"hotbar.{i}"
                if key in action:
                    action[key] = False
        if not spec.drop:
            if "drop" in action:
                action["drop"] = False
        if not spec.inventory:
            if "inventory" in action:
                action["inventory"] = False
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

    def _blank_pov(self) -> np.ndarray:
        return np.zeros((self._image_height, self._image_width, 3), dtype=np.uint8)

    def _parse_obs(self, raw) -> Observation:
        if isinstance(raw, dict) and "full" in raw and hasattr(raw["full"], "DESCRIPTOR"):
            proto = raw["full"]
            pov   = raw.get("pov") if isinstance(raw.get("pov"), np.ndarray) else \
                    raw.get("rgb") if isinstance(raw.get("rgb"), np.ndarray) else \
                    self._blank_pov()
        elif hasattr(raw, "DESCRIPTOR"):
            proto = raw
            pov   = self._extract_pov_proto(raw)
        else:
            return Observation(
                position=Position(),
                surrounding_blocks=np.full((3, 3, 3), "air", dtype=object),
                target_block=None,
                target_block_pos=None,
                inventory=[],
                held_item=None,
                height_info={"floor_y": 0},
                is_on_ground=True,
                velocity=Velocity(),
                block_collisions=[],
                pov=self._blank_pov(),
            )

        inventory              = self._parse_inventory_proto(proto)
        target_block, target_pos = self._parse_target_proto(proto)
        return Observation(
            position           = self._parse_position_proto(proto),
            surrounding_blocks = self._parse_surrounding_proto(proto),
            target_block       = target_block,
            target_block_pos   = target_pos,
            inventory          = inventory,
            held_item          = inventory[0]["id"] if inventory else None,
            height_info        = self._parse_height_proto(proto),
            is_on_ground       = bool(getattr(proto, "is_on_ground", True)),
            velocity           = self._parse_velocity_proto(proto),
            block_collisions   = self._parse_collisions_proto(proto),
            pov                = pov,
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

    def _parse_inventory_proto(self, proto) -> list[dict]:
        result = []
        for i, item in enumerate(getattr(proto, "inventory", [])):
            count = int(getattr(item, "count", 0))
            if count > 0:
                result.append({
                    "slot":  i,
                    "id":    str(getattr(item, "translation_key", "")),
                    "count": count,
                })
        return result

    def _parse_target_proto(
        self, proto
    ) -> tuple[str | None, tuple[int, int, int] | None]:
        rc = getattr(proto, "raycast_result", None)
        if rc is not None and getattr(rc, "type", 0) == 1:
            tb = getattr(rc, "target_block", None)
            if tb:
                key = getattr(tb, "translation_key", None)
                name = str(key) if key else None
                pos  = (int(getattr(tb, "x", 0)),
                        int(getattr(tb, "y", 0)),
                        int(getattr(tb, "z", 0)))
                return name, pos
        return None, None

    def _parse_surrounding_proto(self, proto) -> np.ndarray:
        arr = np.full((3, 3, 3), "air", dtype=object)
        # craftground sends ABSOLUTE world coordinates in BlockInfo.x/y/z.
        # Convert to relative array indices by subtracting the player's block position.
        px = math.floor(float(getattr(proto, "x", 0)))
        py = math.floor(float(getattr(proto, "y", 0)))
        pz = math.floor(float(getattr(proto, "z", 0)))
        for block in getattr(proto, "surrounding_blocks", []):
            bx = int(getattr(block, "x", 0))
            by = int(getattr(block, "y", 0))
            bz = int(getattr(block, "z", 0))
            dx = (bx - px) + 1
            dy = (by - py) + 1
            dz = (bz - pz) + 1
            if 0 <= dx < 3 and 0 <= dy < 3 and 0 <= dz < 3:
                arr[dx, dy, dz] = str(getattr(block, "translation_key", "air"))
        return arr

    def _parse_height_proto(self, proto) -> dict:
        entries = list(getattr(proto, "height_info", []))
        if entries:
            return {"floor_y": int(getattr(entries[0], "height", 0))}
        return {"floor_y": 0}

    def _parse_collisions_proto(self, proto) -> list[str]:
        return [
            str(getattr(c, "block_name", ""))
            for c in getattr(proto, "block_collisions", [])
        ]
