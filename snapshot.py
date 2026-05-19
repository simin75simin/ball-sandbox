"""Dump a handful of keyframes from sim.py as PNGs for visual inspection."""
from pathlib import Path
import numpy as np
from PIL import Image
import sim

frames_at = [5, 15, 30, 60, 120, 240, 480, 600]
out_root = Path(__file__).with_name("snapshots")
out_root.mkdir(exist_ok=True)


def snap(use_collide, subdir):
    out_dir = out_root / subdir
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    rng = np.random.default_rng(sim.SEED)
    pos, vel, _ = sim.init_cluster(rng)
    bg = sim.make_background()
    cc = np.zeros(sim.N_CELLS, dtype=np.int32)
    cu = np.zeros(sim.N_CELLS, dtype=np.int32)
    cs = np.zeros(sim.N_CELLS, dtype=np.int32)
    bi = np.zeros(sim.N_BALLS, dtype=np.int32)
    prev = np.zeros_like(pos)
    target = set(frames_at)
    for fi in range(1, max(frames_at) + 1):
        for _ in range(sim.SUBSTEPS):
            np.copyto(prev, pos)
            sim._physics_substep(pos, vel, prev, cc, cu, cs, bi, use_collide)
        if fi in target:
            frame = bg.copy()
            colors = sim.compute_spectrum_colors(pos)
            sim._render(pos, colors, frame, sim.BALL_R, sim.CX, sim.CY,
                        sim.CONTAINER_R)
            Image.fromarray(frame).save(out_dir / f"frame_{fi:04d}.png")
    print(f"[{subdir}] saved {len(target)} frames")


if __name__ == "__main__":
    snap(use_collide=True,  subdir="collide")
    snap(use_collide=False, subdir="nocollide")
