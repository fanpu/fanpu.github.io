"""Shared colours and paths for the Spark kernel series figures.

The plots use mlstyle's blog look, which shares its font, line width, ink and fills with the
architecture figures. Bars and areas take the soft fills. Lines and dots take the STRONG version of the
same colour. Run the figure scripts with an environment that has mlstyle installed
(pip install -e ~/.claude/plotting-style), pillow and numpy.
"""
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from mlstyle import mpl as ms  # noqa: E402
from mlstyle import tokens as T  # noqa: E402
from PIL import Image  # noqa: E402

ms.use("blog")

OUT = Path(__file__).resolve().parents[2] / "assets/img/posts/spark-kernels"
OUT.mkdir(parents=True, exist_ok=True)

INK = T.INK
GREY = T.INK3          # connectors between two dots
LINE = 1.0             # points, the outline of every box, bar and axis
DASH = (0, (4, 2.5))
SMALL = 10.5           # points, on a figure 4.8 in wide that is shown about 420 px wide

# One meaning per colour across every post in the series.
MATMUL = T.FILLS["matmul"]          # matrix multiplies, compute-bound work
MEMORY = T.FILLS["elementwise"]     # elementwise and reduction kernels, memory traffic
ATTENTION = T.FILLS["attention"]
BEFORE = T.FILLS["before"]          # torch compiled, before a custom kernel
AFTER = T.FILLS["after"]            # with the custom kernel
REST = T.FILLS["rest"]
YELLOW = T.FILLS["yellow"]
STRONG = {T.FILLS[k]: v for k, v in T.STRONG.items()}      # fill -> the colour of its dots and lines
PANEL = "#F2F3F5"                   # the registers of one program, like a kernel in the architecture figures


def note(ax, text, xy, dx=0, dy=0, ha="left", va="center", size=SMALL, halo=True, **kw):
    """Text at a data point, moved by (dx, dy) points, with a white halo so gridlines don't cross it."""
    kw.setdefault("annotation_clip", False)
    t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size, **kw)
    if halo:
        t.set_path_effects([withStroke(linewidth=3.5, foreground="white")])
    return t


def dots(ax, x, y, fill, scale=1.0, **kw):
    """Dots in the strong version of a fill colour."""
    return ms.dots(ax, x, y, STRONG.get(fill, fill), scale=1.2 * scale, **kw)


def strong(key):
    """A name -> fill key with the colours that dots and lines use."""
    return {name: STRONG.get(fill, fill) for name, fill in key.items()}


def names(ax, ys, labels):
    """Name the rows of a horizontal chart. Rows are categories, so they have no tick marks."""
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0)


def save(fig, name):
    """Write <name>.svg, which stays sharp at any size and zoom."""
    ms.save(fig, OUT / name, ("svg",))


# ---- Drawn figures and GIFs. Coordinates run 0 to 100 across, and one unit is UNIT points. -----
UNIT = 4.8 * 72 * 0.97 / 100


def mix(c, t):
    """Blend colour c with white, t = 0 white, t = 1 full colour."""
    return tuple(1 - t * (1 - np.array(to_rgb(c))))


def canvas(height, title, subtitle=None):
    """A figure whose drawing area is 100 x `height` units, under a centred title and subtitle."""
    head = 4 + 17.55 * (title.count("\n") + 1) + (13.65 * (subtitle.count("\n") + 1) if subtitle else 0) + 7
    total = head + height * UNIT + 5
    fig = plt.figure(figsize=(4.8, total / 72), layout="none")
    ax = fig.add_axes([0.015, 5 / total, 0.97, height * UNIT / total])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    ms.fig_titles(fig, title, subtitle)
    return fig, ax


def box(ax, x, y, w, h, fc="white", lw=LINE, ls="-", ec=INK, **kw):
    return ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, **kw))


def panel(ax, x, y, w, h, fc=PANEL):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5", fc=fc, ec=INK, lw=LINE))


def label(ax, x, y, text, size=SMALL, ha="center", va="center", **kw):
    ax.text(x, y, text, fontsize=size, ha=ha, va=va, linespacing=1.15, **kw)


def arrow(ax, a, b, lw=LINE):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=5,head_width=2.2", mutation_scale=1, color=INK, lw=lw,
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
    keys = [INK, MATMUL, MEMORY, ATTENTION, BEFORE, AFTER, YELLOW, PANEL, "#ffffff"]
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
