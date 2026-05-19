"""Balls falling inside a big ring — offline mp4 renderer.

Inspired by "2^27 balls dropped inside a circle"
(https://www.youtube.com/watch?v=7IE2kM6vyAw).

  - 2D circular container + gravity
  - Uniform-grid spatial hashing for neighbor queries (O(N) avg)
  - PBD position projection for ball-ball overlap and walls
  - Numba JIT for the hot loops
  - imageio + ffmpeg for mp4 output

Tweak the CONFIG block below to taste.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from numba import njit, prange

# ---------- CONFIG ----------
N_BALLS         = 22_000          # total ball count
WIDTH, HEIGHT   = 900, 900        # canvas px
CONTAINER_R     = 270.0           # container radius (px) — sized to be ~filled at rest
BALL_R          = 1.6             # ball radius (px)
GRAVITY         = 280.0           # px/s²
DT              = 1.0 / 240.0     # physics sub-step
SUBSTEPS        = 4               # sub-steps per frame → 240 Hz physics
FPS             = 60
DURATION_S      = 10              # video length
RESTITUTION     = 0.55            # wall bounce
DAMPING         = 0.9997          # global velocity damping per step
PBD_ITERS       = 1               # PBD relaxation iterations per substep
PBD_PUSH        = 0.08            # position-correction fraction per relaxation
OUT_PATH        = Path(__file__).with_name("output.mp4")
SEED            = 7

# --- initial cluster ---
CLUSTER_X_OFF       = 0.0
CLUSTER_Y_FROM_TOP  = 35.0
CLUSTER_R           = 65.0        # small dot, ~24% of container R
# ----------------------------

CX, CY = WIDTH * 0.5, HEIGHT * 0.5
# Cell side must be >= 2r; clamp to >=1px to keep N_CELLS sane for sub-pixel balls
CELL = max(2.0 * BALL_R, 1.0)
GRID_W = int(math.ceil(WIDTH  / CELL)) + 2
GRID_H = int(math.ceil(HEIGHT / CELL)) + 2
N_CELLS = GRID_W * GRID_H


# ---------------- physics core (Numba) ----------------

@njit(cache=True, fastmath=True)
def _cell_index(x, y, cell, gw):
    cx = int(x / cell) + 1
    cy = int(y / cell) + 1
    return cy * gw + cx


@njit(cache=True, fastmath=True)
def _count_cells_serial(pos, cell_count, cell, gw):
    n = pos.shape[0]
    for i in range(n):
        idx = _cell_index(pos[i, 0], pos[i, 1], cell, gw)
        cell_count[idx] += 1


@njit(cache=True, fastmath=True)
def _scatter_balls(pos, cell_start, cell_cursor, ball_idx, cell, gw):
    n = pos.shape[0]
    for i in range(n):
        idx = _cell_index(pos[i, 0], pos[i, 1], cell, gw)
        slot = cell_start[idx] + cell_cursor[idx]
        ball_idx[slot] = i
        cell_cursor[idx] += 1


@njit(cache=True, fastmath=True, parallel=True)
def _resolve_collisions(pos, cell_start, cell_count, ball_idx,
                        cell, gw, gh, ball_r, push_scale):
    """PBD position projection: for each ball, walk its own cell + 8 neighbors,
    push apart any overlap (i and j move half each). push_scale<1 spreads the
    fix across multiple iterations for smoother dispersal. If two balls are
    coincident (d≈0), use a stable pseudo-random direction from (i,j) to break
    the singularity.
    """
    n = pos.shape[0]
    delta = np.zeros_like(pos)
    diam = 2.0 * ball_r
    diam2 = diam * diam
    half_push = 0.5 * push_scale
    for i in prange(n):
        xi = pos[i, 0]; yi = pos[i, 1]
        cxi = int(xi / cell) + 1
        cyi = int(yi / cell) + 1
        dx_sum = 0.0; dy_sum = 0.0
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                ccx = cxi + ox
                ccy = cyi + oy
                if ccx < 0 or ccx >= gw or ccy < 0 or ccy >= gh:
                    continue
                cidx = ccy * gw + ccx
                start = cell_start[cidx]
                cnt = cell_count[cidx]
                for k in range(cnt):
                    j = ball_idx[start + k]
                    if j == i:
                        continue
                    dx = pos[j, 0] - xi
                    dy = pos[j, 1] - yi
                    d2 = dx * dx + dy * dy
                    if d2 < diam2:
                        if d2 > 1e-10:
                            d = math.sqrt(d2)
                            overlap = (diam - d) * half_push
                            inv = 1.0 / d
                            nx = dx * inv
                            ny = dy * inv
                        else:
                            ang = (i * 0.6180339887 + j * 0.2718281828) * 6.2831853
                            nx = math.cos(ang)
                            ny = math.sin(ang)
                            overlap = diam * half_push
                        dx_sum -= nx * overlap
                        dy_sum -= ny * overlap
        delta[i, 0] = dx_sum
        delta[i, 1] = dy_sum
    for i in prange(n):
        pos[i, 0] += delta[i, 0]
        pos[i, 1] += delta[i, 1]


@njit(cache=True, fastmath=True, parallel=True)
def _wall_constraint(pos, vel, cx, cy, R, ball_r, restitution):
    n = pos.shape[0]
    R_eff = R - ball_r
    R2 = R_eff * R_eff
    for i in prange(n):
        dx = pos[i, 0] - cx
        dy = pos[i, 1] - cy
        d2 = dx * dx + dy * dy
        if d2 > R2:
            d = math.sqrt(d2)
            nx = dx / d
            ny = dy / d
            pos[i, 0] = cx + nx * R_eff
            pos[i, 1] = cy + ny * R_eff
            vn = vel[i, 0] * nx + vel[i, 1] * ny
            if vn > 0.0:
                vel[i, 0] -= (1.0 + restitution) * vn * nx
                vel[i, 1] -= (1.0 + restitution) * vn * ny


@njit(cache=True, fastmath=True, parallel=True)
def _integrate(pos, vel, dt, gravity, damping):
    n = pos.shape[0]
    for i in prange(n):
        vel[i, 1] += gravity * dt
        vel[i, 0] *= damping
        vel[i, 1] *= damping
        pos[i, 0] += vel[i, 0] * dt
        pos[i, 1] += vel[i, 1] * dt


@njit(cache=True, fastmath=True)
def _recover_velocity(pos, prev, vel, dt):
    """Re-derive velocity from the PBD-projected position change."""
    n = pos.shape[0]
    inv = 1.0 / dt
    for i in range(n):
        vel[i, 0] = (pos[i, 0] - prev[i, 0]) * inv
        vel[i, 1] = (pos[i, 1] - prev[i, 1]) * inv


# ---------------- rendering (Numba) ----------------

@njit(cache=True, fastmath=True, parallel=True)
def _render(pos, colors, frame, ball_r, cx, cy, R):
    """Rasterize every ball as a solid disc (no AA — fine for tiny balls).
    `frame` is H×W×3 uint8 pre-filled with the background."""
    H = frame.shape[0]
    W = frame.shape[1]
    r_i = int(math.ceil(ball_r))
    rr2 = ball_r * ball_r
    n = pos.shape[0]
    for i in prange(n):
        x = pos[i, 0]
        y = pos[i, 1]
        cr = colors[i, 0]
        cg = colors[i, 1]
        cb = colors[i, 2]
        ix = int(x); iy = int(y)
        for dy in range(-r_i, r_i + 1):
            yy = iy + dy
            if yy < 0 or yy >= H:
                continue
            for dx in range(-r_i, r_i + 1):
                xx = ix + dx
                if xx < 0 or xx >= W:
                    continue
                if dx * dx + dy * dy <= rr2:
                    frame[yy, xx, 0] = cr
                    frame[yy, xx, 1] = cg
                    frame[yy, xx, 2] = cb


def make_background():
    """Container outline on a dark backdrop, pre-rendered and copied each frame."""
    bg = np.full((HEIGHT, WIDTH, 3), 12, dtype=np.uint8)
    ys, xs = np.ogrid[:HEIGHT, :WIDTH]
    d2 = (xs - CX) ** 2 + (ys - CY) ** 2
    inside = d2 <= (CONTAINER_R + 1) ** 2
    ring   = (d2 <= (CONTAINER_R + 3) ** 2) & (d2 >= (CONTAINER_R - 1) ** 2)
    bg[inside] = (24, 26, 32)
    bg[ring]   = (220, 220, 230)
    return bg


def _hsv_to_rgb(h, s, v):
    h = h * 6.0
    s = np.broadcast_to(s, h.shape).astype(np.float64)
    v = np.broadcast_to(v, h.shape).astype(np.float64)
    i = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


def make_stream_colors(n, cycles=8):
    """Rainbow cycle along spawn order — for a 'colored ribbon' look."""
    idx = np.arange(n, dtype=np.float64)
    hues = (idx / n * cycles) % 1.0
    return _hsv_to_rgb(hues, 0.88, 1.0)


def init_cluster(rng):
    """Place every ball in a small disk near the top of the container, with
    light initial velocity jitter so they spread enough to make the spectrum
    visible."""
    cx_emit = CX + CLUSTER_X_OFF
    cy_emit = CY - CONTAINER_R + CLUSTER_Y_FROM_TOP
    rs = CLUSTER_R * np.sqrt(rng.random(N_BALLS))
    ths = 2.0 * np.pi * rng.random(N_BALLS)
    pos = np.stack([cx_emit + rs * np.cos(ths),
                    cy_emit + rs * np.sin(ths)], axis=1).astype(np.float64)
    vel = np.zeros_like(pos)
    return pos, vel, (cx_emit, cy_emit)


_Y_TOP    = CY - CONTAINER_R
_Y_BOTTOM = CY + CONTAINER_R
_Y_SPAN   = _Y_BOTTOM - _Y_TOP


def compute_spectrum_colors(pos):
    """Per-frame ball colors from current y: container top = red, bottom = violet."""
    y_norm = np.clip((pos[:, 1] - _Y_TOP) / _Y_SPAN, 0.0, 1.0)
    hue = y_norm * 0.83
    return _hsv_to_rgb(hue, 0.92, 1.0)


def _physics_substep(pos, vel, prev, cell_count, cell_cursor,
                     cell_start, ball_idx, use_collide):
    """One physics substep.

    Order matters:
      1. semi-implicit Euler integrate (v then x)
      2. (optional) PBD ball-ball collisions — position only
      3. derive v from position delta (the PBD canonical move)
      4. wall constraint LAST — project pos back in, reflect normal velocity

    Step 4 must come after step 3, otherwise _recover_velocity will overwrite
    the wall's reflected velocity with the position-derived one and balls
    appear stuck against the wall.
    """
    _integrate(pos, vel, DT, GRAVITY, DAMPING)
    if use_collide:
        for _ in range(PBD_ITERS):
            cell_count.fill(0)
            _count_cells_serial(pos, cell_count, CELL, GRID_W)
            np.cumsum(cell_count[:-1], out=cell_start[1:])
            cell_start[0] = 0
            cell_cursor.fill(0)
            _scatter_balls(pos, cell_start, cell_cursor, ball_idx,
                           CELL, GRID_W)
            _resolve_collisions(pos, cell_start, cell_count, ball_idx,
                                CELL, GRID_W, GRID_H, BALL_R, PBD_PUSH)
    _recover_velocity(pos, prev, vel, DT)
    _wall_constraint(pos, vel, CX, CY, CONTAINER_R, BALL_R, RESTITUTION)


def run(use_collide=True, out_path=None, label=""):
    if out_path is None:
        out_path = Path(__file__).with_name(
            "output_collide.mp4" if use_collide else "output_nocollide.mp4")
    rng = np.random.default_rng(SEED)
    tag = f"[{label}] " if label else ""
    print(f"{tag}init {N_BALLS} balls (r={BALL_R}) in cluster R={CLUSTER_R} "
          f"({CLUSTER_Y_FROM_TOP}px below container top)")
    print(f"{tag}mode: {'with ball-ball collisions' if use_collide else 'wall-only'}")
    pos, vel, _ = init_cluster(rng)
    bg = make_background()

    cell_count  = np.zeros(N_CELLS, dtype=np.int32)
    cell_cursor = np.zeros(N_CELLS, dtype=np.int32)
    cell_start  = np.zeros(N_CELLS, dtype=np.int32)
    ball_idx    = np.zeros(N_BALLS, dtype=np.int32)
    prev_buf    = np.zeros_like(pos)

    n_frames = FPS * DURATION_S
    print(f"{tag}rendering {n_frames} frames -> {out_path}")

    writer = imageio.get_writer(
        str(out_path), fps=FPS, codec="libx264",
        quality=None, macro_block_size=1, pixelformat="yuv420p",
        ffmpeg_params=["-crf", "24", "-preset", "medium",
                       "-movflags", "+faststart"],
    )

    sim_t = 0.0
    t_render_total = 0.0
    t_sim_total = 0.0
    try:
        for fi in range(n_frames):
            t_sim0 = time.perf_counter()
            for _ in range(SUBSTEPS):
                np.copyto(prev_buf, pos)
                _physics_substep(pos, vel, prev_buf, cell_count, cell_cursor,
                                 cell_start, ball_idx, use_collide)
                sim_t += DT
            t_sim_total += time.perf_counter() - t_sim0

            t_r0 = time.perf_counter()
            frame = bg.copy()
            colors = compute_spectrum_colors(pos)
            _render(pos, colors, frame, BALL_R, CX, CY, CONTAINER_R)
            writer.append_data(frame)
            t_render_total += time.perf_counter() - t_r0

            if fi % 60 == 0 or fi == n_frames - 1:
                print(f"  {tag}frame {fi+1:4d}/{n_frames}  "
                      f"sim={t_sim_total:6.1f}s  render={t_render_total:6.1f}s")
    finally:
        writer.close()

    print(f"{tag}done. video: {out_path.resolve()}")


if __name__ == "__main__":
    run(use_collide=False, label="no-collide")
