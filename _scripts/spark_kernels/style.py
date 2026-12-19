"""Shared colours and paths for the Spark kernel series figures.

Run the figure scripts with an environment that has mlstyle installed
(pip install -e ~/.claude/plotting-style), pillow and numpy.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from mlstyle import tokens as T  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "assets/img/posts/spark-kernels"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, VERMILION, GREEN, PURPLE, ORANGE, SKY = T.PALETTE
INK, INK2, INK3 = T.INK, T.INK2, T.INK3

# One meaning per colour across every post in the series.
MATMUL = BLUE          # matrix multiplies, compute-bound work
MEMORY = VERMILION     # elementwise and reduction kernels, memory traffic
ATTENTION = PURPLE
BEFORE = INK3          # PyTorch as compiled, before a custom kernel
AFTER = GREEN          # with the custom kernel


def save(fig, name):
    """Write <name>.png with mlstyle, plus the lossless .webp the site serves (PNGs are excluded from _site)."""
    from mlstyle import mpl as ms
    from PIL import Image

    ms.save(fig, OUT / name)
    Image.open(OUT / f"{name}.png").save(OUT / f"{name}.webp", lossless=True, method=6)
