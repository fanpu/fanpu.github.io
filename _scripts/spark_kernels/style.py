"""Shared colours and paths for the Spark kernel series figures.

The plots use mlstyle's outlined look, which matches the architecture figures: Roboto, thick black
outlines, square bars, soft fills and a full box. Run the figure scripts with an environment that has
mlstyle installed (pip install -e ~/.claude/plotting-style), pillow and numpy.
"""
import io
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # fallback fonts have no weight 300
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from mlstyle import mpl as ms  # noqa: E402
from mlstyle import tokens as T  # noqa: E402
from PIL import Image  # noqa: E402

ms.use("outlined")

OUT = Path(__file__).resolve().parents[2] / "assets/img/posts/spark-kernels"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#000000"
DASH = (0, (2.4, 1.6))
SMALL = 11             # points, on a figure 4.8 in wide that is shown about 420 px wide

# One meaning per colour across every post in the series.
MATMUL = T.FILLS["matmul"]          # matrix multiplies, compute-bound work
MEMORY = T.FILLS["elementwise"]     # elementwise and reduction kernels, memory traffic
ATTENTION = T.FILLS["attention"]
BEFORE = T.FILLS["before"]          # torch compiled, before a custom kernel
AFTER = T.FILLS["after"]            # with the custom kernel
REST = T.FILLS["rest"]
YELLOW = T.FILLS["yellow"]
PANEL = "#F2F3F5"                   # the registers of one program, like a kernel in the architecture figures


def note(ax, text, xy, dx=0, dy=0, ha="left", va="center", size=SMALL, halo=True, **kw):
    """Text at a data point, moved by (dx, dy) points, with a white halo so gridlines don't cross it."""
    kw.setdefault("annotation_clip", False)
    t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size, **kw)
    if halo:
        t.set_path_effects([withStroke(linewidth=3.5, foreground="white")])
    return t


def names(ax, ys, labels):
    """Name the rows of a horizontal chart. Rows have no gridlines."""
    ax.set_yticks(ys, labels)
    ax.grid(False, axis="y")


def save(fig, name):
    """Write <name>.png with mlstyle, plus the lossless .webp the site serves (PNGs are excluded from _site)."""
    ms.save(fig, OUT / name)
    Image.open(OUT / f"{name}.png").convert("RGB").save(OUT / f"{name}.webp", lossless=True, method=6)


# ---- Drawn figures and GIFs. Coordinates run 0 to 100 across, and one unit is UNIT points. -----
UNIT = 4.8 * 72 * 0.97 / 100


def mix(c, t):
    """Blend colour c with white, t = 0 white, t = 1 full colour."""
    return tuple(1 - t * (1 - np.array(to_rgb(c))))


def canvas(height, title, subtitle=None):
    """A figure whose drawing area is 100 x `height` units, under a centred title and subtitle."""
    head = 4 + 19.5 * (title.count("\n") + 1) + (16 * (subtitle.count("\n") + 1) if subtitle else 0) + 5
    total = head + height * UNIT + 5
    fig = plt.figure(figsize=(4.8, total / 72), layout="none")
    ax = fig.add_axes([0.015, 5 / total, 0.97, height * UNIT / total])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    ms.fig_titles(fig, title, subtitle)
    return fig, ax


def box(ax, x, y, w, h, fc="white", lw=2.3, ls="-", ec=INK, **kw):
    return ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, **kw))


def panel(ax, x, y, w, h, fc=PANEL):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5", fc=fc, ec=INK, lw=2.3))


def label(ax, x, y, text, size=SMALL, ha="center", va="center", **kw):
    ax.text(x, y, text, fontsize=size, ha=ha, va=va, linespacing=1.15, **kw)


def arrow(ax, a, b, lw=2.3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=5,head_width=3", mutation_scale=1, color=INK, lw=lw,
                                 shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt"))


def grab(fig):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, durations, name):
    """Write <name>.gif with one palette for all frames, so colours don't flicker between them."""
    w, h = frames[0].size
    keys = [INK, MATMUL, MEMORY, ATTENTION, BEFORE, AFTER, YELLOW, PANEL, T.GRID, "#ffffff"]
    sheet = Image.new("RGB", (w, h * 5), "white")
    for i, f in enumerate([frames[0], frames[len(frames) // 2], frames[-2], frames[-1]]):
        sheet.paste(f, (0, i * h))
    for i, c in enumerate(keys):        # large swatches keep a colour that covers few pixels
        sheet.paste(Image.new("RGB", (w // len(keys), h), tuple(round(255 * v) for v in to_rgb(c))), (i * w // len(keys), 4 * h))
    pal = sheet.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    rgb = pal.getpalette()
    for k in range(0, len(rgb), 3):     # the page is pure white, so near-white must be too
        if min(rgb[k:k + 3]) >= 250:
            rgb[k:k + 3] = [255, 255, 255]
    pal.putpalette(rgb)
    out = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out[0].save(OUT / f"{name}.gif", save_all=True, append_images=out[1:], duration=durations, loop=0, optimize=True)
