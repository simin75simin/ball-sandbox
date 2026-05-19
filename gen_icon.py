"""Generate BallSandbox.ico — a procedural snapshot of the simulation: a
ringed circle filled with the spectrum-colored ball cluster. Bundled at
multiple resolutions for Windows."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).with_name("icon.ico")


def hsv_to_rgb(h, s=0.92, v=1.0):
    h6 = h * 6.0
    i = int(h6) % 6
    f = h6 - int(h6)
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    r, g, b = [
        (v, q, p, p, t, v),
        (t, v, v, q, p, p),
        (p, p, t, v, v, q),
    ]
    return int(r[i] * 255), int(g[i] * 255), int(b[i] * 255)


def render(size: int) -> Image.Image:
    """Render at 4x super-sampling, then LANCZOS down to `size`."""
    sup = 4
    s = size * sup
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    cx = cy = s / 2
    R = s * 0.46
    # Dark interior fill
    d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=(18, 20, 30, 255))
    # Silver outer ring
    ring_w = max(2, s // 80)
    d.ellipse((cx - R, cy - R, cx + R, cy + R),
              outline=(230, 235, 245, 255), width=ring_w)

    # Particles, colored by y (top=red → bottom=violet); denser near the bottom
    rng = np.random.default_rng(42)
    n_target = 2200 if size >= 48 else 1100
    pts = []
    safe_R = R - 6 * sup
    while len(pts) < n_target:
        x = rng.uniform(cx - safe_R, cx + safe_R)
        y = rng.uniform(cy - safe_R, cy + safe_R)
        if (x - cx) ** 2 + (y - cy) ** 2 > safe_R ** 2:
            continue
        y_norm = (y - (cy - safe_R)) / (2 * safe_R)
        accept_p = 0.25 + 0.95 * y_norm ** 1.5
        if rng.random() > accept_p:
            continue
        pts.append((x, y, y_norm))

    ball_r = max(2, int(s * 0.012))
    for x, y, yn in pts:
        col = hsv_to_rgb(yn * 0.83)
        d.ellipse((x - ball_r, y - ball_r, x + ball_r, y + ball_r),
                  fill=(*col, 255))

    # Top-left highlight arc
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.arc((cx - R + 3, cy - R + 3, cx + R - 3, cy + R - 3),
           start=200, end=260, fill=(255, 255, 255, 110), width=ring_w * 2)
    glow = glow.filter(ImageFilter.GaussianBlur(s // 60))
    img = Image.alpha_composite(img, glow)

    return img.resize((size, size), Image.LANCZOS)


def main():
    sizes = [16, 24, 32, 48, 64, 128, 256]
    big = render(256)
    big.save(OUT, format="ICO", sizes=[(s, s) for s in sizes])
    big.save(OUT.with_suffix(".png"))
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
