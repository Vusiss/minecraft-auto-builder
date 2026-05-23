from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from learning_env import MinecraftEnv, RewardSpec, ActionSpec
from reward import (
    StructureTarget,
    compute_reward,
    is_terminal,
    _nearest_unbuilt,
    _tk_to_id,
)


CAMERA_DELTAS = np.array(
    [-30.0, -15.0, -5.0, -2.0, 0.0, 2.0, 5.0, 15.0, 30.0], dtype=np.float32
)
N_CAM = len(CAMERA_DELTAS)

POS_SCALE  = 32.0
DIST_SCALE = 32.0

OBS_DIM = 42


class MinecraftBuildEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        structure_name: str,
        target: StructureTarget,
        inventory,
        max_steps: int = 10_000,
        port: int = 8025,
        viewer: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        self.structure_name = structure_name
        self.target         = target
        self.inventory      = inventory
        self.max_steps      = max_steps
        self.render_mode    = render_mode
        self._port          = port
        self._viewer        = viewer

        unique_ids = sorted(set(target.id_map.values()))
        self._vocab: dict[str, int] = {"minecraft:air": 0}
        for i, bid in enumerate(unique_ids, start=1):
            self._vocab[bid] = i
        self._unknown_idx = len(self._vocab)
        self._vocab_size  = self._unknown_idx + 1

        self.action_space = spaces.MultiDiscrete(
            [2, 2, 2, 2, 2, 2, 2,
             2,
             N_CAM,
             N_CAM],
            dtype=np.int64,
        )

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self._mc_env: MinecraftEnv | None = None
        self._placed_blocks: set[tuple[int, int, int]] = set()
        self._step_count: int = 0
        self._prev_obs = None
        self._last_pov: np.ndarray = np.zeros((180, 320, 3), dtype=np.uint8)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        if self._mc_env is None:
            self._mc_env = self._make_mc_env()
            self._mc_env.__enter__()

        mc_obs = self._mc_env.reset()

        self._placed_blocks = set()
        self._step_count    = 0
        self._prev_obs      = mc_obs
        self._last_pov      = mc_obs.pov

        return self._encode(mc_obs), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._mc_env is not None, "Call reset() before step()."

        mc_action = self._decode(action)
        mc_obs, _, env_done, truncated, _ = self._mc_env.step(mc_action)

        reward, info = compute_reward(
            mc_obs, self._prev_obs, self.target, self._placed_blocks
        )
        self._step_count += 1
        self._prev_obs    = mc_obs
        self._last_pov    = mc_obs.pov

        terminated = env_done or is_terminal(
            mc_obs, self._placed_blocks, self.target,
            max_steps=self.max_steps, step=self._step_count,
        )

        info["placed"]   = len(self._placed_blocks)
        info["total"]    = self.target.total
        info["progress"] = len(self._placed_blocks) / max(self.target.total, 1)

        return self._encode(mc_obs), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return self._last_pov
        return None

    def close(self) -> None:
        if self._mc_env is not None:
            self._mc_env.__exit__(None, None, None)
            self._mc_env = None

    def _make_mc_env(self) -> MinecraftEnv:
        return MinecraftEnv(
            inventory=self.inventory,
            viewer=self._viewer,
            reward_spec=RewardSpec(
                block_placed=0.0,
                block_broken=0.0,
                step_penalty=0.0,
                fall_off_world=0.0,
            ),
            action_spec=ActionSpec(
                movement=True,
                camera=True,
                attack=False,
                use=True,
                hotbar=False,
                drop=False,
                inventory=False,
            ),
            port=self._port,
            verbose=False,
        )

    def _encode(self, obs) -> np.ndarray:
        tgt = self.target

        cx = (tgt.x_min + tgt.x_max) / 2.0
        cy = (tgt.y_min + tgt.y_max) / 2.0
        cz = (tgt.z_min + tgt.z_max) / 2.0
        rel_x = (obs.position.x - cx) / POS_SCALE
        rel_y = (obs.position.y - cy) / POS_SCALE
        rel_z = (obs.position.z - cz) / POS_SCALE

        yaw_n   = obs.position.yaw   / 180.0
        pitch_n = obs.position.pitch / 90.0

        vx, vy, vz = obs.velocity.x, obs.velocity.y, obs.velocity.z
        on_ground = float(obs.is_on_ground)
        floor_y_n = obs.height_info.get("floor_y", 0) / POS_SCALE

        px = math.floor(obs.position.x)
        py = math.floor(obs.position.y)
        pz = math.floor(obs.position.z)
        block_feats: list[float] = []
        for dx in range(3):
            for dy in range(3):
                for dz in range(3):
                    raw = str(obs.surrounding_blocks[dx, dy, dz])
                    bid = _tk_to_id(raw)
                    idx = self._vocab.get(bid, self._unknown_idx)
                    block_feats.append(idx / self._vocab_size)

        next_coord, next_dist = _nearest_unbuilt(obs, tgt, self._placed_blocks)
        if next_coord is not None:
            dx = next_coord[0] - obs.position.x
            dy = next_coord[1] - obs.position.y
            dz = next_coord[2] - obs.position.z
            d  = max(next_dist, 1e-6)
            dir_feat = [dx / d, dy / d, dz / d]
            dist_n   = next_dist / DIST_SCALE
        else:
            dir_feat = [0.0, 0.0, 0.0]
            dist_n   = 0.0

        progress = len(self._placed_blocks) / max(tgt.total, 1)

        vec = np.array(
            [rel_x, rel_y, rel_z,
             yaw_n, pitch_n,
             vx, vy, vz,
             on_ground,
             floor_y_n,
             *block_feats,
             *dir_feat,
             dist_n,
             progress],
            dtype=np.float32,
        )
        assert vec.shape == (OBS_DIM,), f"OBS_DIM mismatch: {vec.shape}"
        return vec

    def _decode(self, action: np.ndarray) -> dict:
        from craftground.environment.action_space import no_op_v2

        a  = action
        mc = no_op_v2()

        mc["forward"] = bool(a[0])
        mc["back"]    = bool(a[1])
        mc["left"]    = bool(a[2])
        mc["right"]   = bool(a[3])
        mc["jump"]    = bool(a[4])
        mc["sneak"]   = bool(a[5])
        mc["sprint"]  = bool(a[6])
        mc["use"]     = bool(a[7])

        mc["camera_pitch"] = float(CAMERA_DELTAS[int(a[8])])
        mc["camera_yaw"]   = float(CAMERA_DELTAS[int(a[9])])

        return mc
