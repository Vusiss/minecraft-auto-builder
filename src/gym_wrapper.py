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
    _dist_to_bbox,
    WANDERING_MARGIN,
)

# ---------------------------------------------------------------------------
# Nowy system: agent może swobodnie obracać kamerą i podchodzić DO bloku.
# Patrzy na sąsiedni blok i klika Use, żeby postawić docelowy.
# ---------------------------------------------------------------------------

POS_SCALE    = 32.0
DIST_SCALE   = 32.0
VEL_SCALE    = 10.0
CAMERA_SPEED =  2.0   # stopni obrotu kamery na krok; 5° powodowało overshooting i oscylacje

# Akcje: forward back left right jump sneak use | pitch(3) yaw(3)
N_ACTIONS = 9

# Obserwacja (OBS_DIM elementów):
#   [0-2]  rel_x, rel_z, rel_y     — pozycja względem bbox centre / POS_SCALE
#   [3-5]  vx, vy, vz              — prędkość / VEL_SCALE
#   [6]    progress                 — placed / total ∈ [0, 1]
#   [7-8]  dir_x, dir_z            — poziomy wektor (world frame) do nearest unbuilt
#   [9]    dy_n                     — (target.y − agent.y) / POS_SCALE (błąd pionowy)
#   [10]   dist3d_n               — dystans 3D / DIST_SCALE
#   [11]   aim_on_target           — 1 jeśli crosshair sąsiaduje z niezbudowanym docelowym
#   [12]   delta_yaw_n             — błąd yaw do nearest unbuilt / 180  (>0: obróć w prawo)
#   [13]   delta_pitch_n           — błąd pitch do nearest unbuilt / 90  (>0: patrz niżej)
#   [14]   hor_dist_n             — dystans poziomy / DIST_SCALE
OBS_DIM = 15

WANDER_TIMEOUT  = 200
P_USE_NO_AIM    = -0.3   # kara za naciśnięcie Use gdy crosshair nie jest przy unbuilt target
AIM_ANGLE_SCALE = 60.0   # stopni; potencjał celowania spada liniowo do 0 przy tym błędzie
R_AIM_ANGLE_MAX =  0.04  # maksymalny potencjał celowania (błąd=0°); nagradzana RÓŻNICA, nie poziom

SPAWN_MIN_R =  2.0
SPAWN_MAX_R = 20.0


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

        # 7 binarnych + pitch(3) + yaw(3)
        self.action_space = spaces.MultiDiscrete(
            [2, 2, 2, 2, 2, 2, 2, 3, 3],
            dtype=np.int64,
        )

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self._mc_env: MinecraftEnv | None = None
        self._placed_blocks: set[tuple[int, int, int]] = set()
        self._any_placed_blocks: set[tuple[int, int, int]] = set()
        self._step_count: int = 0
        self._wander_steps: int = 0
        self._arrived: bool = False
        self._prev_obs = None
        self._last_pov: np.ndarray = np.zeros((180, 320, 3), dtype=np.uint8)
        self._last_aim: float = 0.0
        self._last_angle_err_deg: float = float("inf")
        self._last_inside: bool = False

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        if self._mc_env is None:
            import fcntl
            _lock = open("/tmp/craftground_build.lock", "w")
            try:
                fcntl.flock(_lock.fileno(), fcntl.LOCK_EX)
                if self._mc_env is None:
                    self._mc_env = self._make_mc_env()
                    self._mc_env.__enter__()
                    mc_obs = self._mc_env.reset()
            finally:
                fcntl.flock(_lock.fileno(), fcntl.LOCK_UN)
                _lock.close()
        else:
            mc_obs = self._mc_env.reset()

        tgt = self.target
        cx         = (tgt.x_min + tgt.x_max) / 2.0
        cz         = (tgt.z_min + tgt.z_max) / 2.0
        scaffold_y = tgt.y_min - 1

        angle   = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        radius  = float(self.np_random.uniform(SPAWN_MIN_R, SPAWN_MAX_R))
        spawn_x = cx + radius * math.cos(angle)
        spawn_z = cz + radius * math.sin(angle)
        spawn_y = float(tgt.y_max) + 1.0   # y_max+1: wszystkie bloki poniżej I scaffold w zasięgu (4.62 < 5 bloków creative)

        # Yaw skierowany na centrum, pitch=0 (patrzy poziomo).
        yaw_to_center = math.degrees(math.atan2(-(cx - spawn_x), cz - spawn_z))

        self._mc_env.add_commands([
            # Przywróć dziurę z poprzedniego epizodu: wypełnij cały słup kamieniem
            (f"fill {tgt.x_min} {scaffold_y} {tgt.z_min} "
             f"{tgt.x_max} {tgt.y_max} {tgt.z_max} minecraft:stone"),
            # Wyczyść obszar budowy (scaffold na scaffold_y zostaje)
            (f"fill {tgt.x_min} {tgt.y_min} {tgt.z_min} "
             f"{tgt.x_max} {tgt.y_max} {tgt.z_max} minecraft:air"),
            f"tp @p {spawn_x:.1f} {spawn_y:.1f} {spawn_z:.1f} {yaw_to_center:.1f} 0",
        ])
        mc_obs = self._mc_env.no_op_step()

        self._placed_blocks     = set()
        self._any_placed_blocks = set()
        self._step_count        = 0
        self._wander_steps      = 0
        self._arrived           = False
        self._last_aim          = 0.0
        self._prev_obs          = mc_obs
        self._last_pov          = mc_obs.pov

        return self._encode(mc_obs), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._mc_env is not None, "Call reset() before step()."

        mc_action = self._decode(action)
        mc_obs, _, env_done, truncated, _ = self._mc_env.step(mc_action)

        # Stan, z którego agent podejmował tę akcję (ustawiony przez poprzedni _encode):
        #   prev_aim_flag — czy crosshair był na celu (dla kary P_USE_NO_AIM),
        #   prev_aim_pot  — potencjał kątowy tego stanu (dla shapingu różnicowego).
        prev_aim_flag = self._last_aim
        prev_aim_pot  = self._angle_potential(
            self._last_angle_err_deg, self._last_inside,
        )

        reward, info = compute_reward(
            mc_obs, self._prev_obs, self.target,
            self._placed_blocks, self._any_placed_blocks,
        )

        # Kara za naciśnięcie Use gdy crosshair nie był przy niezbudowanym celu.
        if action[6] == 1 and prev_aim_flag == 0:
            reward += P_USE_NO_AIM
            info["use_no_aim"] = P_USE_NO_AIM

        self._step_count += 1
        self._prev_obs    = mc_obs
        self._last_pov    = mc_obs.pov

        # _encode aktualizuje self._last_* do NOWEGO stanu (po akcji).
        obs_vec = self._encode(mc_obs)

        # Nagroda kątowa jako POTENCJAŁ (różnica), nie poziom: nagradza obrót
        # kamery W KIERUNKU celu, ale trzymanie nieruchomej kamery daje ΔΦ=0,
        # więc nie da się farmić punktów samym celowaniem bez stawiania bloków.
        curr_aim_pot = self._angle_potential(
            self._last_angle_err_deg, self._last_inside,
        )
        angle_r = R_AIM_ANGLE_MAX * (curr_aim_pot - prev_aim_pot)
        reward += angle_r
        info["aim_angle"] = angle_r

        terminated = env_done or is_terminal(
            mc_obs, self._placed_blocks, self.target,
        )
        truncated = truncated or (self._step_count >= self.max_steps)

        if _dist_to_bbox(mc_obs.position, self.target) <= WANDERING_MARGIN:
            self._arrived      = True
            self._wander_steps = 0
        elif self._arrived:
            self._wander_steps += 1
            if self._wander_steps >= WANDER_TIMEOUT:
                truncated = True

        info["placed"]        = len(self._placed_blocks)
        info["placed_any"]    = len(self._any_placed_blocks)
        info["total"]         = self.target.total
        info["progress"]      = len(self._placed_blocks) / max(self.target.total, 1)
        info["wander_steps"]  = self._wander_steps
        info["aim_on_target"] = prev_aim_flag

        return obs_vec, reward, terminated, truncated, info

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

    @staticmethod
    def _angle_potential(angle_err_deg: float, inside: bool) -> float:
        """Potencjał celowania ∈ [0,1]: 1 = idealnie wycelowany w najbliższy
        niezbudowany blok, 0 = błąd ≥ AIM_ANGLE_SCALE, brak celu, lub agent
        wewnątrz struktury. Nagradzana jest RÓŻNICA tego potencjału między
        krokami (potential-based shaping), nie jego poziom."""
        if inside or angle_err_deg >= AIM_ANGLE_SCALE:
            return 0.0
        return 1.0 - angle_err_deg / AIM_ANGLE_SCALE

    def _encode(self, obs) -> np.ndarray:
        tgt = self.target

        # [0-2] pozycja względem środka bbox
        cx = (tgt.x_min + tgt.x_max) / 2.0
        cy = (tgt.y_min + tgt.y_max) / 2.0
        cz = (tgt.z_min + tgt.z_max) / 2.0
        rel_x = (obs.position.x - cx) / POS_SCALE
        rel_z = (obs.position.z - cz) / POS_SCALE
        rel_y = (obs.position.y - cy) / POS_SCALE

        # [3-5] prędkość
        vx = obs.velocity.x / VEL_SCALE
        vy = obs.velocity.y / VEL_SCALE
        vz = obs.velocity.z / VEL_SCALE

        # [6] postęp budowy
        progress = len(self._placed_blocks) / max(tgt.total, 1)

        # [7-14] nawigacja do najbliższego niezbudowanego bloku
        next_coord, dist3d = _nearest_unbuilt(obs, tgt, self._placed_blocks)
        if next_coord is not None:
            dx_world = next_coord[0] - obs.position.x
            dz_world = next_coord[2] - obs.position.z
            dy_world = next_coord[1] - obs.position.y
            hor_dist = math.sqrt(dx_world ** 2 + dz_world ** 2)
            d        = max(hor_dist, 1e-6)
            dir_x    = dx_world / d
            dir_z    = dz_world / d
            dy_n     = dy_world / POS_SCALE
            dist3d_n = dist3d / DIST_SCALE
            hor_dist_n = hor_dist / DIST_SCALE
        else:
            dir_x = dir_z = 0.0
            dy_n = dist3d_n = hor_dist_n = 0.0

        # [11] czy crosshair sąsiaduje z niezbudowanym blokiem docelowym?
        tbp = obs.target_block_pos
        aim_on_target = 0.0
        if tbp is not None:
            cx_b, cy_b, cz_b = tbp
            for ddx, ddy, ddz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                nb = (cx_b + ddx, cy_b + ddy, cz_b + ddz)
                if nb in tgt.id_map and nb not in self._placed_blocks:
                    aim_on_target = 1.0
                    break

        # Wewnątrz bbox struktury agent jest otoczony niezbudowanymi blokami
        # → aim_on_target=1 zawsze → omija P_USE_NO_AIM i zbiera R_AIM_STEP za darmo.
        inside = (tgt.x_min <= obs.position.x <= tgt.x_max and
                  tgt.y_min <= obs.position.y <= tgt.y_max and
                  tgt.z_min <= obs.position.z <= tgt.z_max)
        if inside:
            aim_on_target = 0.0
        self._last_aim    = aim_on_target
        self._last_inside = inside

        # [12-13] błąd kątowy kamery do najbliższego niezbudowanego bloku.
        # Pozytywna delta_yaw_n → obróć w prawo (a[8]=2).
        # Pozytywna delta_pitch_n → patrz niżej (a[7]=2).
        if next_coord is not None:
            tx, ty, tz = next_coord
            eye_y = obs.position.y + 1.62
            ddx = tx + 0.5 - obs.position.x
            ddy = ty - 0.5 - eye_y   # górna powierzchnia bloku podpierającego (ty-1), nie sam blok powietrzny
            ddz = tz + 0.5 - obs.position.z
            hor_to_tgt  = math.sqrt(ddx * ddx + ddz * ddz)
            # Minecraft yaw convention: 0°=south(+z), 90°=west(-x)
            desired_yaw   = math.degrees(math.atan2(-ddx, ddz))
            desired_pitch = math.degrees(math.atan2(-ddy, max(hor_to_tgt, 1e-6)))
            d_yaw   = (desired_yaw - obs.position.yaw + 180.0) % 360.0 - 180.0
            d_pitch = desired_pitch - obs.position.pitch
            # Gdy agent jest prosto nad celem (hor≈0), atan2(0,0)=0° to artefakt —
            # yaw nie ma znaczenia gdy patrzymy prosto w dół. Zerujemy sygnał żeby
            # agent nie kręcił się w kierunku yaw=0°.
            if hor_to_tgt > 1.5:
                delta_yaw_n = max(-1.0, min(1.0, d_yaw / 180.0))
            else:
                delta_yaw_n = 0.0
            delta_pitch_n = max(-1.0, min(1.0, d_pitch  /  90.0))
            self._last_angle_err_deg = math.sqrt(d_yaw ** 2 + d_pitch ** 2)
        else:
            delta_yaw_n = delta_pitch_n = 0.0
            self._last_angle_err_deg = float("inf")

        vec = np.array([
            rel_x, rel_z, rel_y,      # [0-2]
            vx, vy, vz,               # [3-5]
            progress,                 # [6]
            dir_x, dir_z,             # [7-8]
            dy_n,                     # [9]
            dist3d_n,                 # [10]
            aim_on_target,            # [11]
            delta_yaw_n,              # [12]  błąd yaw (>0: obróć w prawo)
            delta_pitch_n,            # [13]  błąd pitch (>0: patrz niżej)
            hor_dist_n,               # [14]
        ], dtype=np.float32)

        assert vec.shape == (OBS_DIM,), (
            f"OBS_DIM mismatch: got {vec.shape[0]}, expected {OBS_DIM}"
        )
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
        mc["use"]     = bool(a[6])

        # a[7]: 0=góra(-SPEED), 1=bez zmiany, 2=dół(+SPEED)
        mc["camera_pitch"] = (float(a[7]) - 1.0) * CAMERA_SPEED
        # a[8]: 0=lewo(-SPEED), 1=bez zmiany, 2=prawo(+SPEED)
        mc["camera_yaw"]   = (float(a[8]) - 1.0) * CAMERA_SPEED

        return mc
