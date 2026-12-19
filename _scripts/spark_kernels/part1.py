"""Figures for Part 1, Profiling and the Roofline Model.

Data: spark-llm-kernels RESULTS.md, "What the compiler generates for a step (job 96)"
and "Roofline (pasar job 66)".
"""
import matplotlib.pyplot as plt
import numpy as np
from mlstyle import figsize
from mlstyle import mpl as ms

from style import ATTENTION, INK2, INK3, MATMUL, MEMORY, save

ms.use("blog")

# ---- Figure 1: GPU time per training step by kernel group (job 96) --------------------------
groups = [  # (label, ms per step, kind)
    ("Matrix multiplies", 195.888, "matmul"),
    ("Residual add and RMSNorm", 71.656, "memory"),
    ("Attention", 63.197, "attention"),
    ("SiLU gate", 62.376, "memory"),
    ("Rotary embedding", 30.738, "memory"),
    ("Query/key norm backward", 22.197, "memory"),
    ("Loss", 20.859, "memory"),
    ("Gradient cast to bf16", 12.196, "memory"),
    ("Query/key norm forward", 11.416, "memory"),
    ("Optimizer", 6.465, "memory"),
    ("Everything else", 2.119 + 1.638 + 0.576, "memory"),
]
color = {"matmul": MATMUL, "memory": MEMORY, "attention": ATTENTION}
labels, ms_, kinds = zip(*groups)
total = sum(ms_)
assert abs(total - 501.322) < 0.01

fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.78))
y = np.arange(len(groups))[::-1]
ax.barh(y, ms_, color=[color[k] for k in kinds], height=0.68)
for yi, v in zip(y, ms_):
    ax.annotate(f"{v:.0f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK2)
ax.set_yticks(y, labels)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 240)
ax.set_xlabel("GPU time per training step (ms)")
ms.titles(ax, "Matrix multiplies are 39% of a 501 ms step",
          key={"Matrix multiply": MATMUL, "Attention": ATTENTION, "Elementwise or reduction": MEMORY})
save(fig, "step-breakdown")
plt.close(fig)

# ---- Figure 2: roofline with measured matmuls and a + b (job 66) ----------------------------
PEAK = 95.5      # TFLOPS, 8192^3 bf16 matmul on torch 2.14.1
BW = 228e9       # bytes/s, clone and a + b reach 225 to 230 GB/s


def intensity(m, k, n):
    """FLOPs per byte for a bf16 (m x k) @ (k x n) that reads both inputs and writes the output once."""
    return 2 * m * k * n / (2 * (m * k + k * n + m * n))


mm = [  # (label, shape, measured TFLOPS on torch 2.14.1)
    ("8192 × 8192 × 8192", (8192, 8192, 8192), 95.5),
    ("Attention projection", (65536, 512, 512), 52.9),
    ("MLP up", (65536, 512, 1792), 60.0),
    ("MLP down", (65536, 1792, 512), 83.9),
    ("Output head", (65536, 512, 4096), 59.2),
]
add_I = 1 / 6                     # one bf16 add per two 2-byte reads and one 2-byte write
add_T = BW * add_I / 1e12         # calculated from the measured bandwidth
ridge = PEAK * 1e12 / BW

fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.72))
x = np.logspace(-1.3, 4, 400)
ax.plot(x, np.minimum(PEAK, BW * x / 1e12), color=INK2, lw=1.6, zorder=1)
ax.plot([ridge, ridge], [0.005, PEAK], color=INK3, lw=0.8, ls=(0, (3, 2)), zorder=0)
ax.annotate(f"Ridge ≈ {ridge:.0f} FLOPs/byte", (ridge, 0.012), xytext=(-4, 0), textcoords="offset points",
            ha="right", va="bottom", fontsize=8, color=INK2)
ax.annotate("Memory roof, 228 GB/s", (0.6, BW * 0.6 / 1e12), xytext=(-2, 8), textcoords="offset points",
            rotation=38, rotation_mode="anchor", fontsize=8, color=INK2)
ax.annotate("Compute roof, 95.5 TFLOPS", (10000, PEAK), xytext=(0, 5), textcoords="offset points",
            ha="right", fontsize=8, color=INK2)

train = [(intensity(*shape), t) for name, shape, t in mm if name != "8192 × 8192 × 8192"]
ms.dots(ax, [i for i, _ in train], [t for _, t in train], MATMUL)
ax.annotate("Training-shape\nmatrix multiplies", (255, 52.9), xytext=(-9, -10), textcoords="offset points",
            ha="right", va="top", fontsize=8, color=INK2, linespacing=1.2)
I_big = intensity(8192, 8192, 8192)
ms.dots(ax, [I_big], [95.5], MATMUL)
ax.annotate("8192³ matrix\nmultiply", (I_big, 95.5), xytext=(0, -9), textcoords="offset points",
            ha="center", va="top", fontsize=8, color=INK2, linespacing=1.2)
ms.dots(ax, [add_I], [add_T], MEMORY)
ax.annotate("a + b", (add_I, add_T), xytext=(7, -1), textcoords="offset points", va="center",
            fontsize=8, color=INK2)

ms.log_axis(ax, "x", [0.1, 1, 10, 100, 1000, 10000], fmt=lambda v, _: f"{v:g}")
ms.log_axis(ax, "y", [0.01, 0.1, 1, 10, 100], fmt=lambda v, _: f"{v:g}")
ax.set_ylim(0.01, 200)
ax.set_xlabel("Arithmetic intensity (FLOPs per byte)")
ms.titles(ax, "Matrix multiplies sit near the roof, a + b far below",
          ylabel="Throughput (TFLOPS)")
save(fig, "roofline")
plt.close(fig)
print("ok")
