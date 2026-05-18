# 小球落入大圆环 — 物理仿真 + 交互沙盒

## 两个程序

### 1. 离线渲染: [`sim.py`](sim.py)

参考 [2^27 balls dropped inside a circle](https://www.youtube.com/watch?v=7IE2kM6vyAw)
的视觉效果, 用 Python + NumPy + Numba 渲染**仅墙碰撞**版本到 mp4.

```powershell
uv run python sim.py   # 生成 output_nocollide.mp4
```

- 80 000 个亚像素球 (r=0.16) 在 R=380 的圆里
- 同时在圆顶下方释放, 初速 ±220 px/s 抖动
- 颜色按当前 y 算光谱: 容器顶=红, 容器底=紫
- 16 MB, 12 秒

参数都在 [`sim.py`](sim.py) 顶部的 CONFIG 块里.

### 2. 交互式沙盒: [`interactive.py`](interactive.py)

可以实时拖动、添加球、调整物理参数、切换容器形状.

```powershell
uv run python interactive.py
```

#### 操作

| 键 / 鼠标 | 作用 |
|---|---|
| 鼠标左键   | 在光标处加一簇球 |
| 鼠标右键拖 | 持续喷射 |
| `1 / 2 / 3 / 4` | 切换容器: **圆 / 方 / 三角 / 椭圆** |
| `g / h`    | 重力 -/+ |
| `e / r`    | 弹性系数 -/+ (墙反弹) |
| `d / f`    | 阻尼 -/+ (空气阻力) |
| `z / x`    | 球半径 -/+ |
| `q / w`    | 每次添加球数 -/+ |
| `- / =`    | 容器大小 -/+ |
| `space`    | 暂停 / 继续 |
| `c`        | 清空所有球 |
| `esc`      | 退出 |

#### 实现要点

物理: 半隐式欧拉 + 墙约束 + Numba JIT, 60 FPS × 4 子步 = 物理 240 Hz.

四种容器各自的墙约束:
- **圆**: 出 `R-r` 则沿径向投影回 + 反射径向速度
- **方**: 4 个轴对齐面, 每面独立投影/反射
- **三角**: 等边三角形, 3 条边各自的外法向 + apothem (`R/2`)
- **椭圆**: `(x/a)² + (y/b)² > 1` 用径向缩放近似投影, 法向用椭圆梯度

颜色: 每帧根据球的当前 y 算 HSV → RGB (容器顶=红, 容器底=紫).

球的渲染:
- 半径 ≤ 1: 直接戳像素 (用 `pygame.surfarray.pixels3d`)
- 半径 > 1: `pygame.draw.circle` 逐球画

## 关键帧 (sim.py 输出)

![](snapshots/nocollide/frame_0005.png)
![](snapshots/nocollide/frame_0030.png)
![](snapshots/nocollide/frame_0120.png)
![](snapshots/nocollide/frame_0600.png)

t≈0.08s / 0.5s / 2s / 10s — 从顶部小簇释放, 落到底部弹起, 形成甜甜圈空腔, 最后铺底.

## 历史教训 (调试笔记)

- 早期版本墙反射不起作用: 顺序错把 `_recover_velocity` 放在墙约束之后,
  把刚反射出来的速度又用位置差覆盖回去. 修法是墙约束必须放在 `_recover_velocity`
  之后, 见 [sim.py 的 `_physics_substep`](sim.py).
- 球-球碰撞模式被删了, 因为在 r=0.16 + 1.4% 填充率下, PBD 每次只能推 0.04 像素,
  亚像素位移肉眼看不出, 视觉上和无碰撞几乎一样. 想要可见的碰撞效应得用更大的球
  (r ≥ 1.5) 或更高的填充率.

## 参考

- [Ten Minute Physics — Position Based Dynamics](https://matthias-research.github.io/pages/tenMinutePhysics/index.html)
- [Taichi DEM 碰撞检测博客](https://docs.taichi-lang.org/blog/acclerate-collision-detection-with-taichi)
- [2^27 balls dropped inside a circle (YouTube)](https://www.youtube.com/watch?v=7IE2kM6vyAw)
