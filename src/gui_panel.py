"""Integrated pygame control panel for the Minecraft Auto-Builder.

One window: a structure picker (each row annotated with its block count) plus a
RUN/STOP control on the left, and the agent's live Minecraft point-of-view
rendered on the right while inference runs in a background thread.

UI text is intentionally diacritic-free — pygame's bundled font does not carry
Polish glyphs (ł, ś, ż, ...) and would render them as boxes.
"""
from __future__ import annotations

import sys
import threading
import time

import numpy as np
import pygame

from runner import MAX_EP_STEPS, PORT, QUICK_EP_STEPS, multi_model_path

# Structures come straight from the HF dataset — all of them:
# huggingface.co/datasets/mattismegevand/minecraft_builds

# ── layout ────────────────────────────────────────────────────────────────
WINDOW_W, WINDOW_H = 1120, 660
PAD       = 18
LEFT_W    = 380
ROW_H       = 56
SEARCH_RECT = pygame.Rect(PAD, 60, LEFT_W - 2 * PAD, 34)
LIST_TOP    = 110
LIST_BOT    = WINDOW_H - 140
VIDEO_X   = LEFT_W + PAD
VIDEO_Y   = PAD
VIDEO_W   = WINDOW_W - VIDEO_X - PAD
VIDEO_H   = round(VIDEO_W * 9 / 16)
RUN_RECT  = pygame.Rect(PAD, WINDOW_H - 126, LEFT_W - 2 * PAD, 48)
STOP_RECT = pygame.Rect(PAD, WINDOW_H - 70, LEFT_W - 2 * PAD, 48)

# ── colours ───────────────────────────────────────────────────────────────
BG        = (24, 26, 32)
PANEL     = (32, 35, 43)
TEXT      = (232, 234, 238)
MUTED     = (150, 155, 165)
SEL       = (52, 84, 58)
HOVER     = (44, 48, 58)
BORDER    = (60, 64, 76)
ACCENT    = (76, 175, 80)
ACCENT_H  = (102, 200, 106)
STOPCOL   = (196, 72, 72)
STOPCOL_H = (220, 96, 96)
DISABLED  = (70, 73, 82)
BAR_BG    = (45, 48, 58)


def discover_structures() -> list[dict]:
    """List every structure in the HF dataset: name, block count, buildability.

    A structure is buildable when its world-fill volume stays within the engine's
    /fill limit (FILL_CMD_LIMIT); larger ones would crash env construction, so we
    flag them and refuse to launch them rather than blowing up mid-run.
    """
    from utils import _get_db
    from gym_wrapper import FILL_CMD_LIMIT

    g = _get_db()._data.groupby("structure").agg(
        x_min=("x", "min"), x_max=("x", "max"),
        y_min=("y", "min"), y_max=("y", "max"),
        z_min=("z", "min"), z_max=("z", "max"),
        total=("x", "size"),
    )
    vol = ((g["x_max"] - g["x_min"] + 1)
           * (g["y_max"] - g["y_min"] + 2)
           * (g["z_max"] - g["z_min"] + 1))
    out = [
        {"name": name,
         "blocks": int(g.at[name, "total"]),
         "buildable": bool(vol[name] <= FILL_CMD_LIMIT)}
        for name in g.index
    ]
    out.sort(key=lambda d: d["name"])
    return out


class InferenceWorker(threading.Thread):
    """Runs the inference loop off the UI thread, publishing frames + stats."""

    def __init__(self, structure: str, args):
        super().__init__(daemon=True)
        self.structure = structure
        self.episodes = max(1, args.episodes)
        self.deterministic = not args.stochastic
        self.delay = max(0.0, args.delay)
        self.quick = args.quick

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._phase = "Inicjalizacja..."
        self._stats: dict = {}
        self._error: str | None = None
        self.finished = False
        self.stop_event = threading.Event()

    def _set(self, *, phase=None, frame=None, **stats) -> None:
        with self._lock:
            if phase is not None:
                self._phase = phase
            if frame is not None:
                self._frame = frame
            if stats:
                self._stats.update(stats)

    def _fail(self, msg: str) -> None:
        with self._lock:
            self._error = msg
            self._phase = "Blad"

    def snapshot(self):
        with self._lock:
            return self._frame, self._phase, dict(self._stats), self._error, self.finished

    def run(self) -> None:
        env = None
        try:
            from stable_baselines3 import PPO

            from gym_wrapper import MinecraftBuildEnv
            from utils import clean_craftground_saves, resolve_structure

            self._set(phase="Wczytywanie struktury...")
            inv, tgt, name = resolve_structure(self.structure, verbose=False)
            self._set(phase="Szukanie modelu multi24...", total=tgt.total)
            model_path = multi_model_path()
            if model_path is None:
                self._fail("Brak modelu multi24 w models/ (wytrenuj: python train.py).")
                return

            clean_craftground_saves()
            self._set(phase="Uruchamianie Minecrafta... (moze potrwac)")
            env = MinecraftBuildEnv(
                structure_name=name,
                target=tgt,
                inventory=inv,
                max_steps=QUICK_EP_STEPS if self.quick else MAX_EP_STEPS,
                port=PORT,
                viewer=False,  # we draw frames ourselves — no second window
            )

            self._set(phase="Wczytywanie modelu PPO...")
            try:
                model = PPO.load(str(model_path), env=env)
            except ValueError as e:
                if "spaces do not match" in str(e):
                    self._fail("Model multi24 niezgodny ze srodowiskiem "
                               "- wytrenuj ponownie: python train.py")
                    return
                raise

            for ep in range(1, self.episodes + 1):
                if self.stop_event.is_set():
                    break
                obs, _ = env.reset()
                self._set(frame=env._last_pov, phase="Budowanie...", episode=ep,
                          step=0, placed=0, skipped=0, total=tgt.total,
                          progress=0.0, reward=0.0)
                total_reward = 0.0
                step = 0
                while not self.stop_event.is_set():
                    action, _ = model.predict(obs, deterministic=self.deterministic)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    step += 1
                    self._set(
                        frame=env._last_pov, episode=ep, step=step,
                        placed=info.get("placed", 0),
                        total=info.get("total", tgt.total),
                        skipped=info.get("skipped", 0),
                        progress=info.get("progress", 0.0),
                        reward=total_reward,
                    )
                    if self.delay > 0.0:
                        time.sleep(self.delay)
                    if terminated or truncated:
                        break

            self._set(phase="Zatrzymano." if self.stop_event.is_set() else "Gotowe.")
        except Exception as e:  # noqa: BLE001 — surface any failure in the UI
            import traceback
            traceback.print_exc()
            self._fail(f"{type(e).__name__}: {e}")
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
            with self._lock:
                self.finished = True


# ── drawing helpers ─────────────────────────────────────────────────────────

def _font(size: int, bold: bool = False):
    return pygame.font.SysFont(None, size, bold=bold)


def _text(surf, font, s, x, y, color=TEXT) -> None:
    surf.blit(font.render(str(s), True, color), (x, y))


def _frame_surface(frame: np.ndarray) -> pygame.Surface:
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(frame.transpose(1, 0, 2))


def _apply_filter(structures: list[dict], query: str) -> list[dict]:
    q = query.strip().lower()
    if not q:
        return structures
    return [s for s in structures if q in s["name"].lower()]


def _row_at(pos, scroll: int, n: int) -> int | None:
    mx, my = pos
    if not (PAD <= mx <= LEFT_W - PAD):
        return None
    if my < LIST_TOP or my >= LIST_BOT:
        return None
    i = (my - LIST_TOP) // ROW_H + scroll
    return i if 0 <= i < n else None


def _draw_button(screen, rect, label, enabled, hover, base, base_h, fonts) -> None:
    color = DISABLED if not enabled else (base_h if hover else base)
    pygame.draw.rect(screen, color, rect, border_radius=8)
    cy = rect.centery
    if base is ACCENT:  # play triangle
        tx = rect.x + 22
        pygame.draw.polygon(screen, TEXT, [(tx, cy - 9), (tx, cy + 9), (tx + 15, cy)])
    else:  # stop square
        pygame.draw.rect(screen, TEXT, pygame.Rect(rect.x + 18, cy - 8, 16, 16))
    lbl = fonts["btn"].render(label, True, TEXT if enabled else MUTED)
    screen.blit(lbl, (rect.x + 50, cy - lbl.get_height() // 2))


def gui_main(args) -> None:
    print("Wczytywanie listy struktur z datasetu...", flush=True)
    structures = discover_structures()
    if not structures:
        print("[ERROR] Nie udalo sie wczytac struktur z datasetu.")
        sys.exit(1)
    buildable_n = sum(1 for s in structures if s["buildable"])
    print(f"  {len(structures)} struktur ({buildable_n} budowalnych w limicie silnika).")

    pygame.init()
    pygame.display.set_caption("Minecraft Auto-Builder - panel sterowania")
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    try:
        pygame.key.start_text_input()
    except Exception:
        pass
    clock = pygame.time.Clock()
    fonts = {
        "h1":    _font(34, bold=True),
        "h2":    _font(24, bold=True),
        "body":  _font(22),
        "small": _font(18),
        "btn":   _font(24, bold=True),
    }

    query = ""
    filtered = structures
    selected = 0
    scroll = 0
    notice = ""
    visible = max(1, (LIST_BOT - LIST_TOP) // ROW_H)
    worker: InferenceWorker | None = None

    running = True
    while running:
        busy = worker is not None and not worker.finished
        mouse = pygame.mouse.get_pos()
        do_run = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.TEXTINPUT:
                query += event.text
                filtered = _apply_filter(structures, query)
                selected = scroll = 0
                notice = ""
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if query:
                        query = ""
                        filtered = structures
                        selected = scroll = 0
                    else:
                        running = False
                elif event.key == pygame.K_BACKSPACE:
                    query = query[:-1]
                    filtered = _apply_filter(structures, query)
                    selected = scroll = 0
                    notice = ""
                elif event.key == pygame.K_RETURN:
                    do_run = True
                elif event.key in (pygame.K_DOWN, pygame.K_UP) and filtered:
                    step = 1 if event.key == pygame.K_DOWN else -1
                    selected = max(0, min(selected + step, len(filtered) - 1))
                    scroll = min(scroll, selected)
                    if selected >= scroll + visible:
                        scroll = selected - visible + 1
                    notice = ""
            elif event.type == pygame.MOUSEWHEEL:
                scroll = max(0, min(scroll - event.y, max(0, len(filtered) - visible)))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not busy:
                    row = _row_at(event.pos, scroll, len(filtered))
                    if row is not None:
                        selected = row
                        notice = ""
                    if RUN_RECT.collidepoint(event.pos):
                        do_run = True
                elif STOP_RECT.collidepoint(event.pos):
                    worker.stop_event.set()

        if do_run and not busy:
            if not (filtered and 0 <= selected < len(filtered)):
                notice = "Brak pasujacych struktur."
            elif not filtered[selected]["buildable"]:
                notice = "Za duza struktura - silnik ma limit 32768 blokow."
            else:
                notice = ""
                worker = InferenceWorker(filtered[selected]["name"], args)
                worker.start()

        if busy:
            frame, phase, stats, error, _ = worker.snapshot()
        elif notice:
            frame, stats, error, phase = None, {}, None, notice
        elif worker is not None:
            frame, phase, stats, error, _ = worker.snapshot()  # finished run
        else:
            frame, stats, error = None, {}, None
            phase = "Wybierz strukture i kliknij URUCHOM."

        # ── draw : left panel ──
        screen.fill(BG)
        pygame.draw.rect(screen, PANEL, pygame.Rect(0, 0, LEFT_W, WINDOW_H))
        pygame.draw.line(screen, BORDER, (LEFT_W, 0), (LEFT_W, WINDOW_H), 1)
        _text(screen, fonts["h1"], "Auto-Builder", PAD, 16)

        # search box
        pygame.draw.rect(screen, (40, 43, 52), SEARCH_RECT, border_radius=6)
        pygame.draw.rect(screen, BORDER, SEARCH_RECT, 1, border_radius=6)
        screen.set_clip(SEARCH_RECT)
        _text(screen, fonts["body"],
              (query + "_") if query else "Szukaj struktury...",
              SEARCH_RECT.x + 8, SEARCH_RECT.y + 5, TEXT if query else MUTED)
        screen.set_clip(None)

        # list
        for vi in range(visible):
            i = scroll + vi
            if i >= len(filtered):
                break
            st = filtered[i]
            rect = pygame.Rect(PAD, LIST_TOP + vi * ROW_H, LEFT_W - 2 * PAD, ROW_H - 8)
            if i == selected:
                pygame.draw.rect(screen, SEL, rect, border_radius=6)
            elif not busy and rect.collidepoint(mouse):
                pygame.draw.rect(screen, HOVER, rect, border_radius=6)
            pygame.draw.rect(screen, BORDER, rect, 1, border_radius=6)
            screen.set_clip(rect)
            _text(screen, fonts["body"], st["name"], rect.x + 12, rect.y + 6,
                  TEXT if st["buildable"] else MUTED)
            if st["buildable"]:
                _text(screen, fonts["small"], f"{st['blocks']} blokow",
                      rect.x + 12, rect.y + 31, MUTED)
            else:
                _text(screen, fonts["small"], f"{st['blocks']} blokow - za duza",
                      rect.x + 12, rect.y + 31, STOPCOL_H)
            screen.set_clip(None)

        _text(screen, fonts["small"],
              f"{len(filtered)}/{len(structures)} struktur"
              + (f"   poz. {selected + 1}" if filtered else ""),
              PAD, LIST_TOP + visible * ROW_H + 4, MUTED)

        _draw_button(screen, RUN_RECT, "URUCHOM", not busy,
                     RUN_RECT.collidepoint(mouse), ACCENT, ACCENT_H, fonts)
        _draw_button(screen, STOP_RECT, "ZATRZYMAJ", busy,
                     STOP_RECT.collidepoint(mouse), STOPCOL, STOPCOL_H, fonts)

        # ── right: live Minecraft view ──
        vr = pygame.Rect(VIDEO_X, VIDEO_Y, VIDEO_W, VIDEO_H)
        pygame.draw.rect(screen, (12, 12, 16), vr)
        if frame is not None:
            surf = pygame.transform.smoothscale(_frame_surface(frame), (VIDEO_W, VIDEO_H))
            screen.blit(surf, (VIDEO_X, VIDEO_Y))
        else:
            msg = fonts["body"].render(phase, True, MUTED)
            screen.blit(msg, (vr.centerx - msg.get_width() // 2,
                              vr.centery - msg.get_height() // 2))
        pygame.draw.rect(screen, BORDER, vr, 2)

        # ── stats panel ──
        sx, sy = VIDEO_X, VIDEO_Y + VIDEO_H + 16
        sel = filtered[selected] if (filtered and 0 <= selected < len(filtered)) else None
        if sel is not None:
            sel_name, sel_blocks = sel["name"], sel["blocks"]
            cel_suffix = "" if sel["buildable"] else "  (za duza - nie zbuduje)"
        else:
            sel_name, sel_blocks, cel_suffix = "Brak wynikow", None, ""
        _text(screen, fonts["h2"], sel_name, sx, sy)
        _text(screen, fonts["small"],
              f"cel: {sel_blocks if sel_blocks is not None else '?'} blokow{cel_suffix}",
              sx + 8, sy + 30, STOPCOL_H if cel_suffix else MUTED)
        _text(screen, fonts["body"], f"Status: {phase}", sx, sy + 58, ACCENT_H)
        _text(screen, fonts["body"],
              f"Epizod {stats.get('episode', 0)}    Krok {stats.get('step', 0)}", sx, sy + 88)
        _text(screen, fonts["body"],
              f"Postawiono {stats.get('placed', 0)}/{stats.get('total', sel_blocks or 1)}"
              f"    pominieto {stats.get('skipped', 0)}", sx, sy + 116)

        prog = float(stats.get("progress", 0.0))
        bar = pygame.Rect(sx, sy + 150, VIDEO_W, 22)
        pygame.draw.rect(screen, BAR_BG, bar, border_radius=4)
        if prog > 0:
            fill = bar.copy()
            fill.width = int(bar.width * max(0.0, min(prog, 1.0)))
            pygame.draw.rect(screen, ACCENT, fill, border_radius=4)
        pygame.draw.rect(screen, BORDER, bar, 1, border_radius=4)
        _text(screen, fonts["small"], f"{prog * 100:.0f}%", bar.right - 48, bar.y + 2)

        _text(screen, fonts["body"], f"Nagroda: {stats.get('reward', 0.0):+.1f}", sx, sy + 184)
        if error:
            _text(screen, fonts["small"], error[:80], sx, sy + 214, STOPCOL_H)

        pygame.display.flip()
        clock.tick(30)

    if worker is not None and not worker.finished:
        worker.stop_event.set()
        worker.join(timeout=15)
    pygame.quit()
