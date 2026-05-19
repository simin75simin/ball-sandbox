"""Interactive ball physics sandbox (pure-NumPy build for PyInstaller).

UI defaults to English; toggle to Chinese with the EN/中文 button in the
top-right of the side panel.
"""
from __future__ import annotations
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import numpy as np
import pygame

# ---------- Layout ----------
HUD_W = 280
WORLD_SIZE = 900
W, H = WORLD_SIZE + HUD_W, WORLD_SIZE
WORLD_OX = HUD_W
WORLD_OY = 0


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    """Find a usable UI font that covers both Latin and CJK."""
    candidates = []
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "msyh.ttc")
    candidates.append(Path("C:/Windows/Fonts/msyh.ttc"))
    candidates.append(Path("C:/Windows/Fonts/simhei.ttf"))
    candidates.append(Path("C:/Windows/Fonts/segoeui.ttf"))
    for p in candidates:
        if p.exists():
            f = pygame.font.Font(str(p), size)
            f.set_bold(bold)
            return f
    return pygame.font.SysFont("arial", size, bold=bold)


COL_BG          = (10, 10, 14)
COL_HUD         = (20, 22, 28)
COL_WORLD_BG    = (24, 24, 30)
COL_WALL        = (220, 220, 230)
COL_TEXT        = (230, 235, 245)
COL_TEXT_DIM    = (160, 170, 185)
COL_ACCENT      = (110, 160, 240)
COL_TRACK       = (45, 50, 60)
COL_HANDLE      = (170, 200, 240)
COL_BTN         = (50, 60, 80)
COL_BTN_HOVER   = (75, 95, 130)
COL_BTN_ON      = (60, 130, 90)
COL_INPUT       = (28, 32, 42)
COL_INPUT_FOCUS = (40, 50, 70)
COL_BORDER      = (90, 100, 120)

I18N = {
    "en": {
        "title":        "Ball Sandbox",
        "shapes":       ["Circle", "Square", "Triangle", "Ellipse"],
        "size":         "Container size",
        "gravity":      "Gravity (px/s²)",
        "restitution":  "Restitution (wall bounce)",
        "damping":      "Damping (lower = faster decay)",
        "radius":       "Ball radius",
        "spawn":        "Balls per click",
        "spawn_hint":   "(or type exact value)",
        "pause":        "Pause",
        "clear":        "Clear",
        "balls":        "Balls",
        "fps":          "FPS",
        "hint":         "L-click = spawn cluster   R-drag = spray",
        "toggle":       "中文",
    },
    "zh": {
        "title":        "小球沙盒",
        "shapes":       ["圆", "方", "三角", "椭圆"],
        "size":         "容器大小",
        "gravity":      "重力 (像素/s²)",
        "restitution":  "弹性 (墙反弹)",
        "damping":      "阻尼 (越小衰减越快)",
        "radius":       "球半径",
        "spawn":        "每次添加球数",
        "spawn_hint":   "(或直接输入)",
        "pause":        "暂停",
        "clear":        "清空",
        "balls":        "球数",
        "fps":          "FPS",
        "hint":         "鼠标左键 = 加一簇   右键拖 = 喷",
        "toggle":       "EN",
    },
}

# Shapes are addressed by index everywhere in the physics code so the
# language can switch without breaking dispatch.
CIRCLE, SQUARE, TRIANGLE, ELLIPSE = 0, 1, 2, 3


@dataclass
class State:
    pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    gravity: float       = 800.0
    restitution: float   = 0.85
    damping: float       = 0.9995
    ball_radius: float   = 3.0
    shape_idx: int       = CIRCLE
    shape_param: float   = 400.0
    paused: bool         = False
    spawn_count: int     = 200
    lang: str            = "en"

    def tr(self, key: str) -> str:
        return I18N[self.lang][key]


# =========================================================================
#                            NumPy physics
# =========================================================================

def integrate(pos: np.ndarray, vel: np.ndarray, dt: float,
              gravity: float, damping: float) -> None:
    vel[:, 1] += gravity * dt
    vel *= damping
    pos += vel * dt


def wall_circle(pos, vel, cx, cy, R, r, rest):
    dx = pos[:, 0] - cx
    dy = pos[:, 1] - cy
    d2 = dx * dx + dy * dy
    R_eff = R - r
    mask = d2 > R_eff * R_eff
    if not mask.any():
        return
    d = np.sqrt(d2[mask])
    nx = dx[mask] / d
    ny = dy[mask] / d
    pos[mask, 0] = cx + nx * R_eff
    pos[mask, 1] = cy + ny * R_eff
    vn = vel[mask, 0] * nx + vel[mask, 1] * ny
    out = vn > 0.0
    if out.any():
        idx = np.where(mask)[0][out]
        nxo, nyo, vno = nx[out], ny[out], vn[out]
        vel[idx, 0] -= (1.0 + rest) * vno * nxo
        vel[idx, 1] -= (1.0 + rest) * vno * nyo


def wall_square(pos, vel, cx, cy, half, r, rest):
    xlo = cx - half + r
    xhi = cx + half - r
    ylo = cy - half + r
    yhi = cy + half - r
    for axis, lo, hi in ((0, xlo, xhi), (1, ylo, yhi)):
        m_lo = pos[:, axis] < lo
        if m_lo.any():
            pos[m_lo, axis] = lo
            sub = m_lo & (vel[:, axis] < 0)
            vel[sub, axis] = -vel[sub, axis] * rest
        m_hi = pos[:, axis] > hi
        if m_hi.any():
            pos[m_hi, axis] = hi
            sub = m_hi & (vel[:, axis] > 0)
            vel[sub, axis] = -vel[sub, axis] * rest


def wall_triangle(pos, vel, cx, cy, R, r, rest):
    """Equilateral triangle, circumradius R, vertex up. Iterate 3 outward
    edge normals + apothem (R/2)."""
    s32 = math.sqrt(3.0) / 2.0
    apothem = R * 0.5 - r
    normals = np.array([[0.0, 1.0], [-s32, -0.5], [s32, -0.5]])
    rel = pos - np.array([cx, cy])
    for nx, ny in normals:
        d = rel[:, 0] * nx + rel[:, 1] * ny
        mask = d > apothem
        if not mask.any():
            continue
        push = d[mask] - apothem
        pos[mask, 0] -= nx * push
        pos[mask, 1] -= ny * push
        rel = pos - np.array([cx, cy])
        vn = vel[mask, 0] * nx + vel[mask, 1] * ny
        out = vn > 0
        if out.any():
            idx = np.where(mask)[0][out]
            vno = vn[out]
            vel[idx, 0] -= (1 + rest) * vno * nx
            vel[idx, 1] -= (1 + rest) * vno * ny


def wall_ellipse(pos, vel, cx, cy, a, b, r, rest):
    """Ellipse (x/a)² + (y/b)² = 1, radial-scaling approximation."""
    a_eff = a - r
    b_eff = b - r
    a2 = a_eff * a_eff
    b2 = b_eff * b_eff
    dx = pos[:, 0] - cx
    dy = pos[:, 1] - cy
    v = (dx * dx) / a2 + (dy * dy) / b2
    mask = v > 1.0
    if not mask.any():
        return
    scale = 1.0 / np.sqrt(v[mask])
    new_dx = dx[mask] * scale
    new_dy = dy[mask] * scale
    pos[mask, 0] = cx + new_dx
    pos[mask, 1] = cy + new_dy
    ngx = new_dx / a2
    ngy = new_dy / b2
    mag = np.sqrt(ngx * ngx + ngy * ngy)
    safe = mag > 1e-12
    if not safe.any():
        return
    nx = np.where(safe, ngx / np.where(safe, mag, 1.0), 0.0)
    ny = np.where(safe, ngy / np.where(safe, mag, 1.0), 0.0)
    vn = vel[mask, 0] * nx + vel[mask, 1] * ny
    out = (vn > 0) & safe
    if out.any():
        idx = np.where(mask)[0][out]
        nxo, nyo, vno = nx[out], ny[out], vn[out]
        vel[idx, 0] -= (1 + rest) * vno * nxo
        vel[idx, 1] -= (1 + rest) * vno * nyo


def step_walls(state: State):
    cx = cy = WORLD_SIZE * 0.5
    R = state.shape_param
    r = state.ball_radius
    rest = state.restitution
    if state.shape_idx == CIRCLE:
        wall_circle(state.pos, state.vel, cx, cy, R, r, rest)
    elif state.shape_idx == SQUARE:
        wall_square(state.pos, state.vel, cx, cy, R, r, rest)
    elif state.shape_idx == TRIANGLE:
        wall_triangle(state.pos, state.vel, cx, cy, R, r, rest)
    elif state.shape_idx == ELLIPSE:
        wall_ellipse(state.pos, state.vel, cx, cy, R, R * 0.65, r, rest)


# =========================================================================
#                            Rendering
# =========================================================================

def hsv_to_rgb_arr(hue: np.ndarray) -> np.ndarray:
    h6 = hue * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    s = 0.92
    v = 1.0
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


def world_y_range(state: State):
    cy = WORLD_SIZE * 0.5
    R = state.shape_param
    if state.shape_idx == ELLIPSE:
        return cy - R * 0.65, cy + R * 0.65
    return cy - R, cy + R


def draw_container(screen, state: State):
    cx = WORLD_OX + WORLD_SIZE // 2
    cy = WORLD_OY + WORLD_SIZE // 2
    R = int(state.shape_param)
    if state.shape_idx == CIRCLE:
        pygame.draw.circle(screen, COL_WALL, (cx, cy), R, 1)
    elif state.shape_idx == SQUARE:
        pygame.draw.rect(screen, COL_WALL, (cx - R, cy - R, 2 * R, 2 * R), 1)
    elif state.shape_idx == TRIANGLE:
        s32 = math.sqrt(3) / 2
        pts = [(cx, cy - R),
               (cx - R * s32, cy + R / 2),
               (cx + R * s32, cy + R / 2)]
        pygame.draw.polygon(screen, COL_WALL, pts, 1)
    elif state.shape_idx == ELLIPSE:
        b = int(R * 0.65)
        pygame.draw.ellipse(screen, COL_WALL, (cx - R, cy - b, 2 * R, 2 * b), 1)


def draw_balls(screen, state: State):
    n = state.pos.shape[0]
    if n == 0:
        return
    top, bot = world_y_range(state)
    y_norm = np.clip((state.pos[:, 1] - top) / (bot - top), 0.0, 1.0)
    colors = hsv_to_rgb_arr(y_norm * 0.83)
    xs = (state.pos[:, 0] + WORLD_OX).astype(np.int32)
    ys = (state.pos[:, 1] + WORLD_OY).astype(np.int32)
    r = int(round(state.ball_radius))
    if r <= 1:
        arr = pygame.surfarray.pixels3d(screen)
        sw, sh = screen.get_size()
        mask = (xs >= 0) & (xs < sw) & (ys >= 0) & (ys < sh)
        arr[xs[mask], ys[mask]] = colors[mask]
        del arr
    else:
        for i in range(n):
            pygame.draw.circle(screen,
                               (int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])),
                               (int(xs[i]), int(ys[i])), r)


def add_balls(state: State, wx: float, wy: float, count: int,
              radius: float = 25.0, vel_jit: float = 60.0):
    if count <= 0:
        return
    rng = np.random.default_rng()
    rs = radius * np.sqrt(rng.random(count))
    ths = 2 * np.pi * rng.random(count)
    new_pos = np.stack([wx + rs * np.cos(ths), wy + rs * np.sin(ths)], axis=1)
    new_vel = rng.uniform(-vel_jit, vel_jit, size=(count, 2))
    state.pos = np.vstack([state.pos, new_pos])
    state.vel = np.vstack([state.vel, new_vel])


# =========================================================================
#                            Widgets
# =========================================================================
# Widget labels are functions returning a string so they can be re-evaluated
# in whatever language is currently active.

LabelFn = Callable[[], str]


class Slider:
    def __init__(self, rect, label_fn: LabelFn, vmin, vmax, value, fmt="{:.2f}",
                 on_change: Callable[[float], None] | None = None,
                 integer: bool = False, log: bool = False):
        self.rect = pygame.Rect(rect)
        self.label_fn = label_fn
        self.vmin, self.vmax = vmin, vmax
        self._value = value
        self.fmt = fmt
        self.on_change = on_change
        self.integer = integer
        self.log = log
        self.dragging = False

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        v = max(self.vmin, min(self.vmax, v))
        if self.integer:
            v = int(round(v))
        self._value = v
        if self.on_change:
            self.on_change(self._value)

    def _frac(self) -> float:
        if self.log:
            lo, hi = math.log(self.vmin), math.log(self.vmax)
            return (math.log(max(self._value, self.vmin)) - lo) / (hi - lo)
        return (self._value - self.vmin) / (self.vmax - self.vmin)

    def _from_frac(self, f: float):
        f = max(0.0, min(1.0, f))
        if self.log:
            lo, hi = math.log(self.vmin), math.log(self.vmax)
            self.value = math.exp(lo + f * (hi - lo))
        else:
            self.value = self.vmin + f * (self.vmax - self.vmin)

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.rect.collidepoint(ev.pos):
                self.dragging = True
                self._from_frac((ev.pos[0] - self.rect.x) / self.rect.width)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self.dragging = False
        elif ev.type == pygame.MOUSEMOTION and self.dragging:
            self._from_frac((ev.pos[0] - self.rect.x) / self.rect.width)
        elif ev.type == pygame.MOUSEWHEEL:
            mx, my = pygame.mouse.get_pos()
            if self.rect.collidepoint((mx, my)):
                step = (self.vmax - self.vmin) * 0.02
                self.value = self._value + ev.y * step

    def draw(self, surf, font, font_small):
        lab = font_small.render(self.label_fn(), True, COL_TEXT_DIM)
        val = font.render(self.fmt.format(self._value), True, COL_TEXT)
        surf.blit(lab, (self.rect.x, self.rect.y - 18))
        surf.blit(val, (self.rect.right - val.get_width(), self.rect.y - 20))
        pygame.draw.rect(surf, COL_TRACK, self.rect, border_radius=3)
        frac = self._frac()
        fill_w = int(self.rect.width * frac)
        if fill_w > 0:
            pygame.draw.rect(surf, COL_ACCENT,
                             (self.rect.x, self.rect.y, fill_w, self.rect.height),
                             border_radius=3)
        hx = self.rect.x + fill_w
        pygame.draw.circle(surf, COL_HANDLE, (hx, self.rect.centery), 6)


class Button:
    def __init__(self, rect, label_fn: LabelFn, on_click: Callable[[], None],
                 toggled_getter: Callable[[], bool] | None = None):
        self.rect = pygame.Rect(rect)
        self.label_fn = label_fn
        self.on_click = on_click
        self.toggled_getter = toggled_getter
        self.hover = False

    def handle(self, ev):
        if ev.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.rect.collidepoint(ev.pos):
                self.on_click()

    def draw(self, surf, font):
        on = self.toggled_getter() if self.toggled_getter else False
        base = COL_BTN_ON if on else (COL_BTN_HOVER if self.hover else COL_BTN)
        pygame.draw.rect(surf, base, self.rect, border_radius=5)
        pygame.draw.rect(surf, COL_BORDER, self.rect, 1, border_radius=5)
        text = font.render(self.label_fn(), True, COL_TEXT)
        surf.blit(text,
                  (self.rect.x + (self.rect.width  - text.get_width())  // 2,
                   self.rect.y + (self.rect.height - text.get_height()) // 2))


class NumberInput:
    def __init__(self, rect, label_fn: LabelFn, value,
                 vmin: int = 0, vmax: int = 1_000_000,
                 on_commit: Callable[[int], None] | None = None):
        self.rect = pygame.Rect(rect)
        self.label_fn = label_fn
        self.value = value
        self.text = str(value)
        self.vmin = vmin
        self.vmax = vmax
        self.on_commit = on_commit
        self.focused = False

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            was = self.focused
            self.focused = self.rect.collidepoint(ev.pos)
            if was and not self.focused:
                self._commit()
        elif self.focused and ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                self._commit()
                self.focused = False
            elif ev.key == pygame.K_ESCAPE:
                self.text = str(self.value)
                self.focused = False
            elif ev.unicode and ev.unicode.isdigit():
                self.text += ev.unicode
                if len(self.text) > 9:
                    self.text = self.text[:9]

    def _commit(self):
        try:
            v = int(self.text) if self.text else self.value
        except ValueError:
            v = self.value
        v = max(self.vmin, min(self.vmax, v))
        self.value = v
        self.text = str(v)
        if self.on_commit:
            self.on_commit(v)

    def draw(self, surf, font, font_small):
        lab = font_small.render(self.label_fn(), True, COL_TEXT_DIM)
        surf.blit(lab, (self.rect.x, self.rect.y - 18))
        color = COL_INPUT_FOCUS if self.focused else COL_INPUT
        pygame.draw.rect(surf, color, self.rect, border_radius=4)
        bc = COL_ACCENT if self.focused else COL_BORDER
        pygame.draw.rect(surf, bc, self.rect, 1, border_radius=4)
        text = font.render(self.text or "0", True, COL_TEXT)
        surf.blit(text, (self.rect.x + 8, self.rect.y + (self.rect.height - text.get_height())//2))
        if self.focused and (pygame.time.get_ticks() // 400) % 2 == 0:
            cx = self.rect.x + 10 + text.get_width()
            pygame.draw.line(surf, COL_TEXT,
                             (cx, self.rect.y + 4), (cx, self.rect.bottom - 4), 1)


# =========================================================================
#                            App
# =========================================================================

class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Ball Sandbox")
        self.font       = load_font(16)
        self.font_bold  = load_font(16, bold=True)
        self.font_small = load_font(13)
        self.font_title = load_font(20, bold=True)
        self.clock = pygame.time.Clock()
        self.state = State()
        self.drag_spawning = False
        self.build_ui()

    def tr(self, key: str) -> str:
        return self.state.tr(key)

    def build_ui(self):
        s = self.state
        margin = 14
        x0 = margin
        bw = HUD_W - 2 * margin

        # Language toggle: top-right of the panel
        toggle_w = 60
        self.lang_btn = Button((HUD_W - toggle_w - margin, 14, toggle_w, 26),
                               lambda: self.tr("toggle"),
                               on_click=self._toggle_lang)

        y = 50
        self.shape_btns = []
        btn_w = (bw - 9) // 4
        for i in range(4):
            r = (x0 + i * (btn_w + 3), y, btn_w, 30)
            self.shape_btns.append(
                Button(r,
                       (lambda i=i: lambda: self.tr("shapes")[i])(),
                       on_click=lambda i=i: setattr(s, "shape_idx", i),
                       toggled_getter=lambda i=i: s.shape_idx == i))
        y += 50

        self.size_sl = Slider((x0, y, bw, 14), lambda: self.tr("size"),
                              60, WORLD_SIZE / 2 - 5, s.shape_param, fmt="{:.0f}",
                              on_change=lambda v: setattr(s, "shape_param", v))
        y += 36
        self.grav_sl = Slider((x0, y, bw, 14), lambda: self.tr("gravity"),
                              0, 3000, s.gravity, fmt="{:.0f}",
                              on_change=lambda v: setattr(s, "gravity", v))
        y += 36
        self.rest_sl = Slider((x0, y, bw, 14), lambda: self.tr("restitution"),
                              0, 1.0, s.restitution, fmt="{:.2f}",
                              on_change=lambda v: setattr(s, "restitution", v))
        y += 36
        self.damp_sl = Slider((x0, y, bw, 14), lambda: self.tr("damping"),
                              0.95, 1.0, s.damping, fmt="{:.4f}",
                              on_change=lambda v: setattr(s, "damping", v))
        y += 36
        self.rad_sl = Slider((x0, y, bw, 14), lambda: self.tr("radius"),
                             0.5, 12, s.ball_radius, fmt="{:.1f}",
                             on_change=lambda v: setattr(s, "ball_radius", v))
        y += 40
        self.spawn_sl = Slider((x0, y, bw, 14), lambda: self.tr("spawn"),
                               1, 50_000, s.spawn_count, fmt="{:.0f}",
                               integer=True, log=True,
                               on_change=lambda v: (setattr(s, "spawn_count", v),
                                                    self._sync_spawn_input(v)))
        y += 24
        self.spawn_in = NumberInput((x0, y, bw, 24), lambda: self.tr("spawn_hint"),
                                    s.spawn_count, vmin=1, vmax=50_000,
                                    on_commit=lambda v: (setattr(s, "spawn_count", v),
                                                         setattr(self.spawn_sl, "_value", v)))
        y += 40

        self.pause_btn = Button((x0, y, (bw - 8) // 2, 32), lambda: self.tr("pause"),
                                on_click=lambda: setattr(s, "paused", not s.paused),
                                toggled_getter=lambda: s.paused)
        self.clear_btn = Button((x0 + (bw - 8) // 2 + 8, y, (bw - 8) // 2, 32),
                                lambda: self.tr("clear"),
                                on_click=self._clear)

        self.controls = [
            self.lang_btn,
            *self.shape_btns,
            self.size_sl, self.grav_sl, self.rest_sl, self.damp_sl, self.rad_sl,
            self.spawn_sl, self.spawn_in,
            self.pause_btn, self.clear_btn,
        ]

    def _toggle_lang(self):
        self.state.lang = "zh" if self.state.lang == "en" else "en"

    def _clear(self):
        self.state.pos = np.zeros((0, 2), dtype=np.float64)
        self.state.vel = np.zeros((0, 2), dtype=np.float64)

    def _sync_spawn_input(self, v: int):
        if not self.spawn_in.focused:
            self.spawn_in.value = v
            self.spawn_in.text = str(v)

    def run(self):
        DT = 1.0 / 60.0
        SUBSTEPS = 4
        sub_dt = DT / SUBSTEPS
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    if not self.spawn_in.focused:
                        running = False
                for c in self.controls:
                    c.handle(ev)
                if ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.pos[0] >= WORLD_OX and not any(
                        c.rect.collidepoint(ev.pos) for c in self.controls
                    ):
                        wx, wy = ev.pos[0] - WORLD_OX, ev.pos[1] - WORLD_OY
                        if ev.button == 1:
                            add_balls(self.state, wx, wy, self.state.spawn_count)
                        elif ev.button == 3:
                            self.drag_spawning = True
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 3:
                    self.drag_spawning = False

            if self.drag_spawning:
                mx, my = pygame.mouse.get_pos()
                if mx >= WORLD_OX:
                    add_balls(self.state, mx - WORLD_OX, my - WORLD_OY,
                              max(5, self.state.spawn_count // 4),
                              radius=8.0, vel_jit=120.0)

            if not self.state.paused and self.state.pos.shape[0] > 0:
                for _ in range(SUBSTEPS):
                    integrate(self.state.pos, self.state.vel, sub_dt,
                              self.state.gravity, self.state.damping)
                    step_walls(self.state)

            self.draw()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()

    def draw(self):
        self.screen.fill(COL_BG)
        pygame.draw.rect(self.screen, COL_WORLD_BG,
                         (WORLD_OX, WORLD_OY, WORLD_SIZE, WORLD_SIZE))
        draw_container(self.screen, self.state)
        draw_balls(self.screen, self.state)

        pygame.draw.rect(self.screen, COL_HUD, (0, 0, HUD_W, H))
        pygame.draw.line(self.screen, COL_BORDER, (HUD_W - 1, 0), (HUD_W - 1, H), 1)

        title = self.font_title.render(self.tr("title"), True, COL_TEXT)
        self.screen.blit(title, (14, 12))

        for c in self.controls:
            if isinstance(c, Slider):
                c.draw(self.screen, self.font_bold, self.font_small)
            elif isinstance(c, NumberInput):
                c.draw(self.screen, self.font, self.font_small)
            else:
                c.draw(self.screen, self.font)

        y = H - 90
        stat = [
            f"{self.tr('balls')}: {self.state.pos.shape[0]:,}",
            f"{self.tr('fps')}:   {self.clock.get_fps():.0f}",
            "",
            self.tr("hint"),
        ]
        for line in stat:
            t = self.font_small.render(line, True, COL_TEXT_DIM)
            self.screen.blit(t, (14, y))
            y += 16


if __name__ == "__main__":
    App().run()
