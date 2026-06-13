from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from learning_env import MinecraftEnv, RewardSpec, ActionSpec
from reward import StructureTarget, compute_build_order, _dist_to_bbox

# ---------------------------------------------------------------------------
# Agent (przebudowa): sekwencyjne stawianie bloków, jeden cel naraz.
#
#   1. dostaje współrzędne JEDNEGO bloku docelowego,
#   2. podlatuje w pobliże (ale nie bliżej niż DMIN),
#   3. celuje w blok SĄSIEDNI (wsparcie) od strony celu,
#   4. gdy geometria jest spełniona (aim_ready), środowisko AUTOMATYCZNIE
#      stawia blok (setblock) i wyznacza następny cel.
#
# AUTO-BUILD zamiast uczonego wyzwalacza: kary za naciśnięcie „buduj" bez
# wycelowania spychały średnią gaussowskiej akcji wyzwalacza głęboko poniżej
# zera już w pierwszych update'ach PPO, po czym P(press)→~0 bez żadnej siły
# powrotnej (gradient entropii nie działa na średnią) — R_BUILD stawał się
# nieosiągalny do końca treningu. Stawianie i tak jest syntetyczne (setblock),
# więc wyzwalacz nie modelował niczego rzeczywistego.
#
# Sterowanie jest CIĄGŁE (Box) — kamera obraca się płynnie, co eliminuje
# skokowe szarpanie ±krok charakterystyczne dla akcji dyskretnych. Podejście
# i celowanie to JEDEN potencjał stanu (nagroda = różnica potencjału, baza
# resetowana przy zmianie celu): cykle dają netto zero (brak farmienia),
# a stan nie jest karany absolutnie — absolutna kara za błąd kąta opłacała
# wycofywanie się od celu (przy pitch≈0 odejście zmniejsza wymagany kąt).
#
# Stawianie realizuje środowisko, bo: (a) okno bloków craftground to tylko
# 3×3×3 wokół gracza, więc bloku stawianego z dystansu ≥1.5 nie dałoby się
# wykryć; (b) raycast zwraca tylko współrzędne trafionego bloku, bez ściany.
# setblock przy poprawnym wycelowaniu czyni detekcję/kolejność deterministyczną.
# ---------------------------------------------------------------------------

POS_SCALE  = 16.0
DIST_SCALE = 16.0
VEL_SCALE  =  5.0
EYE_HEIGHT =  1.62

CAM_MAX_DEG = 6.0    # maks. obrót kamery na krok = akcja[-1..1] × CAM_MAX_DEG
MOVE_DEADZONE = 0.3  # martwa strefa akcji ruchu (mniej drgań start/stop)
# Płynne wygaszanie wpływu yaw blisko celu: przy małym hor kąt do celu jest
# nadczuły na pozycję (osobliwość atan2 przy hor→0). Poniżej INNER yaw=0,
# powyżej OUTER pełny, pomiędzy liniowo — eliminuje skoki kamery przy budowie.
HOR_GUARD_INNER = 1.0
HOR_GUARD_OUTER = 2.5

# Pas wysokości lotu — DYNAMICZNY: zakotwiczony na warstwie BIEŻĄCEGO celu,
# nie na szczycie struktury. Budowa idzie od dołu, więc nad bieżącą warstwą
# jest jeszcze powietrze i agent wspina się clamp-em wraz z postępem budowy.
# Dystans do celu pozostaje ~stały (pion 2.1-4.1 m) niezależnie od wysokości
# budowli, więc dowolnie wysoki schemat jest wykonalny — przy pasie nad y_max
# struktury wyższe niż 2-3 warstwy miały dolne warstwy poza zasięgiem.
ALT_FLOOR_MARGIN = 1   # podłoga = y_celu + 1
ALT_CEIL_MARGIN  = 3   # sufit  = y_celu + 3 (twardy clamp)

# Dystans eye → środek bloku docelowego.
DMIN = 1.5    # spec: nie podchodzić bliżej niż 1.5
DMAX = 6.0    # zasięg budowania; bez bramki zasięgu agent „snajpiłby" bloki
              # ze spawnu (stożek 22° z 8 m to ±3 m luzu) i nie uczył nawigacji
BUILD_AIM_TOL_DEG = 22.0   # maks. błąd kąta do ściany wsparcia, by budowa się powiodła

# Limit objętości komendy fill (vanilla): większe schematy nie dadzą się
# przygotować jednym fill-em przy resecie świata.
FILL_CMD_LIMIT = 32_768

# Nagrody / kary. Shaping (podejście + celowanie) to jeden potencjał stanu
# (patrz _phi) — bez absolutnych kar za stan i bez kar za „złe naciśnięcia"
# (budowa jest automatyczna przy aim_ready).
R_BUILD      = 10.0
R_COMPLETION = 50.0
R_APPROACH   =  0.6    # waga członu podejścia w potencjale (phi_app ∈ (0,1])
PHI_AIM      =  0.75   # waga członu celowania w potencjale (1 − ang_err/180)
P_TIME       = -0.005
P_FLEW_AWAY  = -20.0
P_STUCK      = -1.0    # kara w kroku uznania zacięcia (uczy: nie marudź na celu)
FLEE_DIST    = 35.0

# Detekcja zacięcia: cel niestawialny w STUCK_BUDGET krokach jest odkładany na
# koniec kolejki (retry, gdy dobudują się sąsiedzi); po MAX_RETRIES porzucany.
# To gwarantuje POSTĘP nawet na nieznanej strukturze: sekwencyjna budowa nigdy
# nie wisi w nieskończoność na jednym celu, a deterministyczna polityka w cyklu
# granicznym dostaje INNY cel (inną obserwację) i wychodzi z zapętlenia.
STUCK_BUDGET = 120
MAX_RETRIES  = 2

SPAWN_MIN_R = 4.0
SPAWN_MAX_R = 8.0    # curriculum-lite: krótkie podejścia na start (docelowo 18)

# Sąsiedzi do szukania wsparcia. NAJPIERW 6 ortogonalnych (pod spodem na
# początku — naturalne stawianie na wierzchu), POTEM 20 po skosie. Stawianie
# jest syntetyczne (setblock), więc wsparcie nie musi być fizyczne — służy
# tylko wyznaczeniu punktu celowania. Bez skosów bloki łączone tylko po
# przekątnej (gałęzie drzew, kształty organiczne) były NIESTAWIALNE i blokowały
# całą budowę (np. fantasy-small-pink-tree-2 utykało na 70%).
NEIGHBORS = ((0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
NEIGHBORS_DIAG = tuple(
    (dx, dy, dz)
    for dy in (-1, 0, 1) for dx in (-1, 0, 1) for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0) and (dx, dy, dz) not in NEIGHBORS
)
SUPPORT_SEARCH = NEIGHBORS + NEIGHBORS_DIAG

# Obserwacja (OBS_DIM). Nawigacja (to_fwd/to_side) jest ODDZIELONA od celowania
# (yaw/pitch): agent dochodzi nad cel ruchem w układzie ciała, a kamerą tylko
# patrzy w dół — dzięki czemu wygaszenie yaw blisko celu nie psuje nawigacji.
#   [0] yaw_err_sin   — sin(błąd yaw, wygaszany blisko celu); >0 → cel po prawej
#   [1] yaw_err_cos   — cos(błąd yaw)
#   [2] pitch_err_n   — błąd pitch / 90 (signed); >0 → patrz niżej
#   [3] to_fwd        — kierunek do celu w osi „przód" agenta (∈[-1,1]); do nawigacji
#   [4] to_side       — kierunek do celu w osi „bok" agenta (∈[-1,1]); do nawigacji
#   [5] dist_n        — dystans 3D eye→cel / DIST_SCALE
#   [6] dy_n          — (aim_point.y − eye.y) / POS_SCALE
#   [7] aim_ready     — 1 gdy w zasięgu (d ≤ DMAX) i mały błąd kąta (auto-build stawia blok)
#   [8] in_range      — 1 gdy d ≤ DMAX
#   [9] too_close     — 1 gdy d < DMIN
#   [10] v_fwd        — prędkość w osi „przód" agenta / VEL_SCALE
#   [11] v_side       — prędkość w osi „bok" agenta / VEL_SCALE
#   [12] progress     — postawione / total
#   [13] hor_dist_n   — dystans poziomy eye→cel / DIST_SCALE
#   [14] stuck_frac   — kroki na bieżącym celu / STUCK_BUDGET (∈[0,1]); rośnie,
#                       gdy nie udaje się postawić celu → SYGNAŁ ZACIĘCIA, dzięki
#                       któremu polityka może rozpoznać zapętlenie i zmienić
#                       zachowanie (cofnąć się, podejść inaczej), zamiast trwać
#                       w cyklu granicznym (obserwacja inaczej jest bezpamięciowa)
OBS_DIM = 15


class MinecraftBuildEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        structure_name: str | None = None,
        target: StructureTarget | None = None,
        inventory=None,
        max_steps: int = 10_000,
        port: int = 8025,
        viewer: bool = False,
        render_mode: str | None = None,
        structures: list[tuple[str, StructureTarget]] | None = None,
    ) -> None:
        """Pojedyncza struktura: (structure_name, target). Trening wielostrukturowy:
        structures=[(nazwa, target), ...] — każdy epizod losuje strukturę z puli,
        więc polityka uczy się relacji względem CELU, nie konkretnej budowli."""
        super().__init__()

        if structures is None:
            assert structure_name is not None and target is not None, \
                "Podaj (structure_name, target) albo structures=[...]"
            structures = [(structure_name, target)]
        assert len(structures) > 0, "Pusta pula struktur"
        self._pool = list(structures)

        for name, tgt in self._pool:
            vol = ((tgt.x_max - tgt.x_min + 1)
                   * (tgt.y_max - tgt.y_min + 2)      # + warstwa scaffoldu
                   * (tgt.z_max - tgt.z_min + 1))
            if vol > FILL_CMD_LIMIT:
                raise ValueError(
                    f"Schemat '{name}' za duży dla resetu świata: objętość fill "
                    f"{vol} > {FILL_CMD_LIMIT} bloków."
                )

        # Bieżąca struktura epizodu (przełączana w reset()).
        self.structure_name, self.target = self._pool[0]
        self.inventory      = inventory
        self.max_steps      = max_steps
        self.render_mode    = render_mode
        self._port          = port
        self._viewer        = viewer

        # [przód/tył, lewo/prawo, kamera_pitch] ∈ [-1, 1]; yaw zablokowany,
        # budowa automatyczna przy aim_ready (patrz nagłówek modułu).
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self._mc_env: MinecraftEnv | None = None
        self._build_order: list[tuple[int, int, int]] = []
        self._target_idx: int = 0
        self._placed: set[tuple[int, int, int]] = set()
        self._step_count: int = 0
        self._prev_obs = None
        self._last_pov: np.ndarray = np.zeros((180, 320, 3), dtype=np.uint8)
        self._prev_phi: float = 0.0
        # Detekcja zacięcia (patrz STUCK_BUDGET): licznik kroków na bieżącym
        # celu, liczniki ponowień i zbiór celów porzuconych.
        self._steps_on_target: int = 0
        self._retries: dict[tuple[int, int, int], int] = {}
        self._skipped: set[tuple[int, int, int]] = set()
        # Struktura, której bloki mogą stać w świecie z poprzedniego epizodu —
        # przy zmianie struktury jej obszar trzeba wyczyścić (inaczej resztki
        # wyższej budowli kolidowałyby z pasem lotu nad niższą).
        self._world_dirty_tgt: StructureTarget | None = None

    # ---------------------------------------------------------------- reset --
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

        # Losowanie struktury epizodu z puli (trening wielostrukturowy).
        if len(self._pool) > 1:
            idx = int(self.np_random.integers(len(self._pool)))
        else:
            idx = 0
        self.structure_name, self.target = self._pool[idx]
        tgt = self.target
        cx = (tgt.x_min + tgt.x_max) / 2.0
        cz = (tgt.z_min + tgt.z_max) / 2.0

        # Kolejność budowy PRZED spawnem: kamera startuje wycelowana w punkt
        # celowania pierwszego bloku. Yaw jest potem zablokowany (spawn to
        # jedyna szansa, by go ustawić), a wstępny pitch oszczędza ~10-15
        # kroków rozruchu kamery w każdym epizodzie.
        self._build_order = compute_build_order(tgt)
        self._target_idx  = 0
        self._placed      = set()
        self._step_count  = 0
        self._steps_on_target = 0
        self._retries     = {}
        self._skipped     = set()

        T0 = self._build_order[0]

        angle   = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        radius  = float(self.np_random.uniform(SPAWN_MIN_R, SPAWN_MAX_R))
        spawn_x = cx + radius * math.cos(angle)
        spawn_z = cz + radius * math.sin(angle)
        spawn_y = float(T0[1]) + ALT_FLOOR_MARGIN   # podłoga pasa nad pierwszym celem

        S0 = self._support_of(T0)                   # scaffold pod pierwszym blokiem
        if S0 is not None:
            d0   = (T0[0] - S0[0], T0[1] - S0[1], T0[2] - S0[2])
            aim0 = (S0[0] + 0.5 + 0.5 * d0[0],
                    S0[1] + 0.5 + 0.5 * d0[1],
                    S0[2] + 0.5 + 0.5 * d0[2])
        else:
            aim0 = (T0[0] + 0.5, T0[1] + 0.5, T0[2] + 0.5)
        eye_y       = spawn_y + EYE_HEIGHT
        hor0        = math.hypot(aim0[0] - spawn_x, aim0[2] - spawn_z)
        spawn_yaw   = math.degrees(math.atan2(-(aim0[0] - spawn_x), aim0[2] - spawn_z))
        spawn_pitch = float(np.clip(
            math.degrees(math.atan2(eye_y - aim0[1], max(hor0, 1e-6))), 0.0, 60.0))

        cmds = self._world_reset_commands(self._world_dirty_tgt, tgt)
        cmds.append(
            f"tp @p {spawn_x:.1f} {spawn_y:.1f} {spawn_z:.1f} "
            f"{spawn_yaw:.1f} {spawn_pitch:.1f}"
        )
        self._mc_env.add_commands(cmds)
        self._world_dirty_tgt = tgt
        # Dwa no-op ticki: pierwszy wysyła komendy, drugi gwarantuje obserwację
        # już PO teleporcie — baza potencjału liczona z pozycji sprzed tp
        # dawałaby fałszywy skok shapingowy w pierwszym kroku epizodu.
        self._mc_env.no_op_step()
        mc_obs = self._mc_env.no_op_step()

        self._prev_obs = mc_obs
        self._last_pov = mc_obs.pov

        g = self._aim_geometry(mc_obs)
        self._prev_phi = self._phi(g)
        return self._build_obs(mc_obs, g), {}

    # ----------------------------------------------------------------- step --
    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._mc_env is not None, "Call reset() before step()."

        a = np.asarray(action, dtype=np.float32)

        mc_obs, _, env_done, truncated, _ = self._mc_env.step(self._decode(a))

        g = self._aim_geometry(mc_obs)
        info: dict[str, float] = {}
        reward = P_TIME

        built_now = False
        target_switched = False
        if not g["done"]:
            # Shaping: różnica JEDNEGO potencjału (podejście + celowanie).
            # Różnica potencjału nie zmienia optymalnej polityki — cykle dają
            # netto zero, a żaden stan nie jest karany absolutnie, więc nie
            # opłaca się ani farmić celowania, ani uciekać przed karą za kąt.
            phi = self._phi(g)
            info["shaping"] = phi - self._prev_phi
            reward += phi - self._prev_phi
            self._prev_phi = phi

            # AUTO-BUILD: spełniona geometria ⇒ blok pada natychmiast. Brak
            # uczonego wyzwalacza = brak kar za złe naciśnięcia, więc nic nie
            # wygasza drogi do R_BUILD (patrz nagłówek modułu).
            if g["aim_ready"]:
                T   = g["T"]
                mat = self.target.id_map.get(T, "minecraft:stone")
                self._mc_env.add_commands([f"setblock {T[0]} {T[1]} {T[2]} {mat}"])
                self._placed.add(T)
                self._target_idx += 1
                self._steps_on_target = 0
                reward += R_BUILD
                info["build"] = R_BUILD
                built_now = True
            else:
                # DETEKCJA ZACIĘCIA: zbyt długo bez postawienia bieżącego celu.
                self._steps_on_target += 1
                if self._steps_on_target >= STUCK_BUDGET:
                    self._recover_from_stuck(g["T"], info)
                    reward += P_STUCK
                    self._steps_on_target = 0
                    target_switched = True

        self._step_count += 1
        self._prev_obs = mc_obs
        self._last_pov = mc_obs.pov

        # Geometria PO ewentualnym przejściu do kolejnego celu (dla obserwacji
        # i resetu bazy potencjału — bez tego nowy cel dałby fałszywy skok).
        g_final = self._aim_geometry(mc_obs)
        if built_now or target_switched:
            self._prev_phi = self._phi(g_final)

        # Ukończone = przerobiona cała (rozszerzana o ponowienia) kolejka celów.
        completed = self._target_idx >= len(self._build_order)
        if completed:
            reward += R_COMPLETION
            info["completion"] = R_COMPLETION

        # Strażnik wysokości / ucieczki. Warunek pionowy względem SZCZYTU
        # struktury, nie kotwicy pasa — przy zeskoku build orderu na niższą
        # warstwę kotwica spada zanim clamp ściągnie agenta i warunek względem
        # kotwicy karałby -20 za poprawne postawienie bloku.
        self._clamp_altitude(mc_obs)
        flew_away = (
            mc_obs.position.y > self.target.y_max + ALT_CEIL_MARGIN + 3
            or _dist_to_bbox(mc_obs.position, self.target) > FLEE_DIST
        )
        if flew_away:
            reward += P_FLEW_AWAY
            info["flew_away"] = P_FLEW_AWAY

        terminated = env_done or completed or flew_away
        truncated  = truncated or (self._step_count >= self.max_steps)

        # placed/progress liczone z FAKTYCZNIE postawionych bloków (nie z
        # _target_idx, który rośnie też przy odłożeniu/porzuceniu celu).
        placed_n = len(self._placed)
        info["placed"]        = placed_n
        info["total"]         = self.target.total
        info["progress"]      = placed_n / max(self.target.total, 1)
        info["skipped"]       = len(self._skipped)
        info["aim_on_target"] = 0.0 if g["done"] else (1.0 if g["aim_ready"] else 0.0)
        info["structure"]     = self.structure_name

        return self._build_obs(mc_obs, g_final), reward, terminated, truncated, info

    # --------------------------------------------------------------- render --
    def render(self) -> np.ndarray | None:
        return self._last_pov if self.render_mode == "rgb_array" else None

    def close(self) -> None:
        if self._mc_env is not None:
            self._mc_env.__exit__(None, None, None)
            self._mc_env = None

    # ----------------------------------------------------------- internals --
    def _make_mc_env(self) -> MinecraftEnv:
        return MinecraftEnv(
            inventory=self.inventory,
            viewer=self._viewer,
            reward_spec=RewardSpec(
                block_placed=0.0, block_broken=0.0,
                step_penalty=0.0, fall_off_world=0.0,
            ),
            action_spec=ActionSpec(
                movement=True, camera=True, attack=False,
                use=False,                      # budowanie realizuje setblock, nie ręka gracza
                hotbar=False, drop=False, inventory=False,
            ),
            port=self._port,
            verbose=False,
        )

    def _world_reset_commands(
        self, prev_tgt: StructureTarget | None, tgt: StructureTarget
    ) -> list[str]:
        """Komendy odtwarzające świat na start epizodu (czysta funkcja — bez
        efektów ubocznych, testowalna bez Minecrafta). Przy zmianie struktury
        najpierw sprząta obszar poprzedniej (resztki wyższej budowli kolidowałyby
        z pasem lotu), potem przygotowuje scaffold i pusty plac pod bieżącą."""
        cmds: list[str] = []
        if prev_tgt is not None and prev_tgt is not tgt:
            cmds.append(
                f"fill {prev_tgt.x_min} {prev_tgt.y_min} {prev_tgt.z_min} "
                f"{prev_tgt.x_max} {prev_tgt.y_max} {prev_tgt.z_max} minecraft:air"
            )
            # Scaffold poprzedniej budowli wraca do naturalnej trawy superflat.
            cmds.append(
                f"fill {prev_tgt.x_min} {prev_tgt.y_min - 1} {prev_tgt.z_min} "
                f"{prev_tgt.x_max} {prev_tgt.y_min - 1} {prev_tgt.z_max} "
                f"minecraft:grass_block"
            )
        scaffold_y = tgt.y_min - 1
        cmds.append(
            # Odtwórz słup kamieniem (scaffold + ewentualne ubytki), ...
            f"fill {tgt.x_min} {scaffold_y} {tgt.z_min} "
            f"{tgt.x_max} {tgt.y_max} {tgt.z_max} minecraft:stone"
        )
        cmds.append(
            # ... następnie wyczyść plac budowy (scaffold na scaffold_y zostaje).
            f"fill {tgt.x_min} {tgt.y_min} {tgt.z_min} "
            f"{tgt.x_max} {tgt.y_max} {tgt.z_max} minecraft:air"
        )
        return cmds

    def _decode(self, a: np.ndarray) -> dict:
        from craftground.environment.action_space import no_op_v2
        mc = no_op_v2()
        mc["forward"] = bool(a[0] >  MOVE_DEADZONE)
        mc["back"]    = bool(a[0] < -MOVE_DEADZONE)
        mc["right"]   = bool(a[1] >  MOVE_DEADZONE)
        mc["left"]    = bool(a[1] < -MOVE_DEADZONE)
        mc["jump"]    = False           # pion zablokowany — agent buduje z góry, nie odlatuje
        mc["sneak"]   = False
        # Yaw ZABLOKOWANY: przy budowie z góry yaw jest zbędny (nawigacja ruchem
        # w układzie ciała, celowanie pitch-em), a tylko umożliwiał kręcenie się
        # wokół osi. Pitch swobodny — to nim agent patrzy w dół na cel.
        mc["camera_yaw"]   = 0.0
        mc["camera_pitch"] = float(np.clip(a[2], -1.0, 1.0)) * CAM_MAX_DEG
        return mc

    def _is_occupied(self, c: tuple[int, int, int]) -> bool:
        if c in self._placed:
            return True
        tgt = self.target
        # scaffold: pełna płyta na y_min-1 w obrysie struktury
        return (c[1] == tgt.y_min - 1 and
                tgt.x_min <= c[0] <= tgt.x_max and
                tgt.z_min <= c[2] <= tgt.z_max)

    def _support_of(self, T: tuple[int, int, int]) -> tuple[int, int, int] | None:
        # Ortogonalne najpierw (lepszy punkt celowania — ściana), potem skosy.
        for dx, dy, dz in SUPPORT_SEARCH:
            c = (T[0] + dx, T[1] + dy, T[2] + dz)
            if self._is_occupied(c):
                return c
        return None                            # blok latający → celujemy w środek

    def _recover_from_stuck(self, T: tuple[int, int, int], info: dict) -> None:
        """Reakcja na zacięcie: przejdź dalej, by budowa nie wisiała na jednym
        celu. Pierwsze MAX_RETRIES razy ODŁÓŻ cel na koniec kolejki (gdy dobudują
        się sąsiedzi, będzie łatwiejszy/wykonalny); potem PORZUĆ. Zawsze
        przesuwamy _target_idx → następny krok dostaje INNY cel (inną
        obserwację), więc deterministyczna polityka wychodzi z cyklu."""
        r = self._retries.get(T, 0)
        if r < MAX_RETRIES:
            self._retries[T] = r + 1
            self._build_order.append(T)        # retry później
            info["requeue"] = 1.0
        else:
            self._skipped.add(T)               # nieosiągalny — porzuć
            info["skip"] = 1.0
        self._target_idx += 1

    def _aim_geometry(self, obs) -> dict:
        """Liczy geometrię względem BIEŻĄCEGO celu: dystans, błędy kąta, gotowość
        budowy oraz potencjały podejścia/celowania. done=True gdy brak celu."""
        if self._target_idx >= len(self._build_order):
            return {"done": True}

        p = obs.position
        eye = np.array([p.x, p.y + EYE_HEIGHT, p.z], dtype=np.float64)

        T  = self._build_order[self._target_idx]
        S  = self._support_of(T)
        Tc = np.array([T[0] + 0.5, T[1] + 0.5, T[2] + 0.5], dtype=np.float64)
        d  = float(np.linalg.norm(Tc - eye))

        if S is not None:                      # punkt celowania: ściana wsparcia od strony celu
            dirv = (T[0] - S[0], T[1] - S[1], T[2] - S[2])
            aim = np.array([S[0] + 0.5 + 0.5 * dirv[0],
                            S[1] + 0.5 + 0.5 * dirv[1],
                            S[2] + 0.5 + 0.5 * dirv[2]], dtype=np.float64)
        else:
            aim = Tc

        vec = aim - eye
        hor = math.hypot(vec[0], vec[2])
        desired_pitch = math.degrees(math.atan2(-vec[1], max(hor, 1e-6)))
        d_pitch = desired_pitch - p.pitch
        # Wpływ yaw wygaszany PŁYNNIE przy zbliżaniu (patrząc w dół yaw nie zmienia
        # tego, w co celujemy, a przy hor→0 desired_yaw skacze chaotycznie).
        if hor <= HOR_GUARD_INNER:
            yaw_weight = 0.0
        elif hor >= HOR_GUARD_OUTER:
            yaw_weight = 1.0
        else:
            yaw_weight = (hor - HOR_GUARD_INNER) / (HOR_GUARD_OUTER - HOR_GUARD_INNER)
        desired_yaw = math.degrees(math.atan2(-vec[0], vec[2]))
        d_yaw   = (((desired_yaw - p.yaw + 180.0) % 360.0 - 180.0)) * yaw_weight
        ang_err = math.hypot(d_yaw, d_pitch)

        # Gotowość budowy z CZYSTEJ geometrii: w zasięgu + mały błąd kąta do ściany
        # wsparcia. Nie zależymy od raycastu (jego zasięg bywa < dystans do dna),
        # a obszar budowy jest pusty, więc linia wzroku do wsparcia jest czysta.
        # Bramka d ≤ DMAX jest konieczna: bez niej stożek 22° z dystansu spawnu
        # pozwala stawiać bloki seriami bez podchodzenia (zero nauki nawigacji).
        # aim_ready NIE wymaga już wsparcia: punkt celowania jest zawsze
        # zdefiniowany (ściana wsparcia albo środek bloku latającego), więc
        # każdy cel jest stawialny przy poprawnym kącie i zasięgu.
        in_range  = d <= DMAX
        aim_ready = (ang_err < BUILD_AIM_TOL_DEG and in_range)

        return {
            "done": False, "T": T, "S": S, "eye": eye, "Tc": Tc,
            "d": d, "hor": hor, "d_yaw": d_yaw, "d_pitch": d_pitch,
            "ang_err": ang_err, "aim_ready": aim_ready, "in_range": in_range,
            "too_close": d < DMIN,
            "phi_app": DIST_SCALE / (DIST_SCALE + max(d, DMIN)),
        }

    def _phi(self, g: dict) -> float:
        """Potencjał stanu dla shapingu: rośnie przy zbliżaniu i poprawie
        celowania. Nagroda = φ(s′) − φ(s), baza resetowana przy zmianie celu,
        więc shaping nie zmienia optymalnej polityki (telescoping)."""
        if g["done"]:
            return 0.0
        return (R_APPROACH * g["phi_app"]
                + PHI_AIM * (1.0 - g["ang_err"] / 180.0))

    def _build_obs(self, obs, g: dict) -> np.ndarray:
        if g["done"]:
            return np.zeros(OBS_DIM, dtype=np.float32)

        p = obs.position
        yaw_r = math.radians(p.yaw)
        fwd_x, fwd_z = -math.sin(yaw_r), math.cos(yaw_r)   # oś „przód" agenta
        # Oś „prawo" gracza: przy yaw=0 (twarz na +z/południe) prawa ręka to -x,
        # zgodnie z klawiszem strafe „right" — to_side>0 ⇒ akcja a[1]>0.
        rgt_x, rgt_z = -fwd_z, fwd_x
        v_fwd  = (obs.velocity.x * fwd_x + obs.velocity.z * fwd_z) / VEL_SCALE
        v_side = (obs.velocity.x * rgt_x + obs.velocity.z * rgt_z) / VEL_SCALE

        # Kierunek poziomy do celu w układzie ciała — niezależny od yaw i jego
        # osobliwości; pozwala nawigować (strafe/forward) bez obracania kamerą.
        hvx, hvz = g["Tc"][0] - p.x, g["Tc"][2] - p.z
        hn = math.hypot(hvx, hvz)
        if hn > 1e-6:
            to_fwd  = (hvx * fwd_x + hvz * fwd_z) / hn
            to_side = (hvx * rgt_x + hvz * rgt_z) / hn
        else:
            to_fwd = to_side = 0.0

        dyaw_r = math.radians(g["d_yaw"])
        return np.array([
            math.sin(dyaw_r),
            math.cos(dyaw_r),
            max(-1.0, min(1.0, g["d_pitch"] / 90.0)),
            to_fwd,
            to_side,
            g["d"] / DIST_SCALE,
            (g["Tc"][1] - g["eye"][1]) / POS_SCALE,
            1.0 if g["aim_ready"] else 0.0,
            1.0 if g["in_range"]  else 0.0,
            1.0 if g["too_close"] else 0.0,
            v_fwd,
            v_side,
            len(self._placed) / max(self.target.total, 1),
            g["hor"] / DIST_SCALE,
            min(self._steps_on_target / STUCK_BUDGET, 1.0),   # sygnał zacięcia
        ], dtype=np.float32)

    def _band_anchor_y(self) -> int:
        """Kotwica pasa lotu: warstwa BIEŻĄCEGO celu (budowa od dołu ⇒ nad nią
        jest jeszcze powietrze). Po ukończeniu struktury — jej szczyt."""
        if self._target_idx < len(self._build_order):
            return self._build_order[self._target_idx][1]
        return self.target.y_max

    def _clamp_altitude(self, obs) -> None:
        """Twardo utrzymuje agenta w pasie [kotwica+FLOOR, kotwica+CEIL] przez
        tp — pas wspina się wraz z budową (kolejne warstwy), więc dystans do
        celu jest ~stały niezależnie od wysokości struktury (komenda działa od
        następnego ticka)."""
        anchor = self._band_anchor_y()
        floor = anchor + ALT_FLOOR_MARGIN
        ceil  = anchor + ALT_CEIL_MARGIN
        y = obs.position.y
        if floor <= y <= ceil:
            return
        clamped_y = min(max(y, floor), ceil)
        # KLUCZOWE: tp tylko po Y (x,z,yaw,pitch = ~, bez zmian). Wcześniej tp
        # przekazywał yaw/pitch ze STAREJ obserwacji, więc każde zadziałanie
        # clampa „cofało" kamerę do poprzedniej orientacji — to był ten skok.
        self._mc_env.add_commands([f"tp @p ~ {clamped_y:.2f} ~"])
