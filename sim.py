"""
小球落入大圆环的物理模拟
================================

参考: "2^27 balls dropped inside a circle" 的视觉效果。
本实现:
  - 2D 圆形容器 + 重力
  - 均匀网格空间哈希做邻居查询 (O(N) 平均)
  - PBD 风格的位置投影解决重叠与边界
  - Numba JIT 加速核心循环
  - imageio + ffmpeg 输出 mp4

参数在 CONFIG 区可调.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from numba import njit, prange

# ---------- CONFIG ----------
N_BALLS         = 80_000          # 总球数 (球小了所以加量以保持视觉密度)
WIDTH, HEIGHT   = 900, 900        # 画布像素
CONTAINER_R     = 380.0           # 容器半径
BALL_R          = 0.16            # 球半径 (亚像素 ~ 10x smaller than before)
GRAVITY         = 320.0           # 像素/秒^2
DT              = 1.0 / 240.0     # 物理子步长
SUBSTEPS        = 4               # 每帧子步数 => 物理 240 Hz
FPS             = 60
DURATION_S      = 12              # 视频时长
RESTITUTION     = 0.85            # 墙面反弹 (高 -> 长时间保持弹跳)
DAMPING         = 0.99995         # 全局速度阻尼/步 (接近 1 -> 几乎无空气阻力)
PBD_ITERS       = 1               # 每子步位置投影松弛次数
PBD_PUSH        = 0.25            # 每次松弛的位置修正比例 (碰撞模式用)
SEED            = 7

# --- 初始点簇参数 ---
CLUSTER_X_OFF   = 0.0
CLUSTER_Y_FROM_TOP = 30.0
CLUSTER_R       = 22.0            # 视觉上像个点
CLUSTER_VEL_JIT = 220.0           # 初速抖动 (±), 让球能竖向铺开形成可见光谱
# ----------------------------

CX, CY = WIDTH * 0.5, HEIGHT * 0.5
# 网格边长至少 1 像素 (亚像素球时避免 N_CELLS 爆炸); 仍保证 >= 2r
CELL = max(2.0 * BALL_R, 1.0)
GRID_W = int(math.ceil(WIDTH  / CELL)) + 2
GRID_H = int(math.ceil(HEIGHT / CELL)) + 2
N_CELLS = GRID_W * GRID_H


# ---------------- 物理核心 (Numba) ----------------

@njit(cache=True, fastmath=True)
def _cell_index(x, y, cell, gw):
    cx = int(x / cell) + 1
    cy = int(y / cell) + 1
    return cy * gw + cx


@njit(cache=True, fastmath=True, parallel=True)
def _count_cells(pos, cell_count, cell, gw):
    n = pos.shape[0]
    for i in prange(n):
        idx = _cell_index(pos[i, 0], pos[i, 1], cell, gw)
        # 并行原子加 -- Numba 在 prange 中对一维 int 数组的 += 不是原子的,
        # 所以这里用 atomic 替代: 用串行 loop. 网格小时影响不大.
        cell_count[idx] += 1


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
    """
    PBD 位置投影: 对每个球, 检查同格 + 8 邻格, 把重叠的对均匀分开.
    push_scale < 1.0 让分离每步只发生一部分, 整体扩散更"缓".
    若两球完全重合 (d≈0), 给一个微小随机方向打破奇异.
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
                            # 完全重合: 用稳定的伪随机方向 (基于索引)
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
            # 投影回边界内
            pos[i, 0] = cx + nx * R_eff
            pos[i, 1] = cy + ny * R_eff
            # 反射法向速度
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
    """根据 PBD 投影后的位置变化校正速度 (位置基方法)."""
    n = pos.shape[0]
    inv = 1.0 / dt
    for i in range(n):
        vel[i, 0] = (pos[i, 0] - prev[i, 0]) * inv
        vel[i, 1] = (pos[i, 1] - prev[i, 1]) * inv


# ---------------- 渲染 (Numba) ----------------

@njit(cache=True, fastmath=True, parallel=True)
def _render(pos, colors, frame, ball_r, cx, cy, R):
    """
    把每个球绘制为实心圆 (反走样比较省, 这里直接硬边).
    frame: H x W x 3 uint8, 已经预先清成背景色.
    在容器外的像素留作墙体外观.
    """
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
    """生成带圆形容器轮廓的背景图."""
    bg = np.full((HEIGHT, WIDTH, 3), 12, dtype=np.uint8)  # 深灰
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
    """按 spawn 顺序生成彩虹色 (循环若干圈), 让喷出的流呈现彩带."""
    idx = np.arange(n, dtype=np.float64)
    hues = (idx / n * cycles) % 1.0
    return _hsv_to_rgb(hues, 0.88, 1.0)


def init_cluster(rng):
    """所有球一次性放在圆顶附近的小簇里, 带轻微初速抖动 (让它们能彼此分开形成可见光谱)."""
    cx_emit = CX + CLUSTER_X_OFF
    cy_emit = CY - CONTAINER_R + CLUSTER_Y_FROM_TOP
    rs = CLUSTER_R * np.sqrt(rng.random(N_BALLS))
    ths = 2.0 * np.pi * rng.random(N_BALLS)
    pos = np.stack([cx_emit + rs * np.cos(ths),
                    cy_emit + rs * np.sin(ths)], axis=1).astype(np.float64)
    vel = rng.uniform(-CLUSTER_VEL_JIT, CLUSTER_VEL_JIT, size=pos.shape)
    return pos, vel, (cx_emit, cy_emit)


_Y_TOP    = CY - CONTAINER_R       # 容器内最高 y
_Y_BOTTOM = CY + CONTAINER_R       # 容器内最低 y
_Y_SPAN   = _Y_BOTTOM - _Y_TOP


def compute_spectrum_colors(pos):
    """根据每球当前 y 在容器内的位置算光谱: 容器顶=红, 容器底=紫."""
    y_norm = np.clip((pos[:, 1] - _Y_TOP) / _Y_SPAN, 0.0, 1.0)
    hue = y_norm * 0.83        # 0=红, 0.83≈紫
    return _hsv_to_rgb(hue, 0.92, 1.0)


def _physics_substep(pos, vel, prev, cell_count, cell_cursor,
                     cell_start, ball_idx, use_collide):
    """一次物理子步.

    顺序很关键:
      1. 积分: 半隐式欧拉 (v 用旧 a 更新, 再用新 v 推 x)
      2. (可选) PBD 球-球碰撞: 只动 position
      3. 从位置改动反推速度 (PBD 的标准做法)
      4. 墙约束 (最后): 把出界的球投影回来 + 反射法向速度

    第 4 步必须在第 3 步之后, 否则墙反射出来的速度会被 _recover_velocity 覆盖,
    球就会卡在墙上不弹起.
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
    print(f"{tag}初始化 {N_BALLS} 球 (r={BALL_R}) 于簇 R={CLUSTER_R} (圆顶下方 {CLUSTER_Y_FROM_TOP}px)")
    print(f"{tag}模式: {'有球-球碰撞' if use_collide else '无球-球碰撞 (仅墙)'}")
    pos, vel, _ = init_cluster(rng)
    bg = make_background()

    cell_count  = np.zeros(N_CELLS, dtype=np.int32)
    cell_cursor = np.zeros(N_CELLS, dtype=np.int32)
    cell_start  = np.zeros(N_CELLS, dtype=np.int32)
    ball_idx    = np.zeros(N_BALLS, dtype=np.int32)
    prev_buf    = np.zeros_like(pos)

    n_frames = FPS * DURATION_S
    print(f"{tag}输出 {n_frames} 帧 -> {out_path}")

    writer = imageio.get_writer(
        str(out_path), fps=FPS, codec="libx264",
        quality=None, macro_block_size=1, pixelformat="yuv420p",
        ffmpeg_params=["-crf", "30", "-preset", "slow",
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

    print(f"{tag}完成. 视频: {out_path.resolve()}")


if __name__ == "__main__":
    run(use_collide=False, label="无碰撞")
