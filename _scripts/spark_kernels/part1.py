"""Figures for Part 1, Profiling and the Roofline Model.

Data: spark-llm-kernels RESULTS.md, "What the compiler generates for a step (job 96)"
and "Roofline (pasar job 66)".
"""
import matplotlib.pyplot as plt
import numpy as np
from mlstyle import figsize
from mlstyle import mpl as ms

from style import AFTER, ATTENTION, BEFORE, INK, INK2, INK3, MATMUL, MEMORY, ORANGE, save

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
ax.set_xlim(0, 275)
ax.set_xlabel("GPU time per training step (ms)")
ms.titles(ax, "Matrix multiplies are 39% of a 501 ms step",
          key={"Matrix multiply": MATMUL, "Attention": ATTENTION, "Elementwise or reduction": MEMORY})
save(fig, "step-breakdown")
plt.close(fig)

# ---- Figure 4: roofline with measured matmuls and a + b (job 66) ----------------------------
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


# ---- Figure 6: matmul TFLOPS before and after the PyTorch upgrade (job 66) -------------------
def upgrade_figure():
    rows = [  # (label, torch 2.9.1, torch 2.14.1), RESULTS.md "Roofline (pasar job 66)"
        ("8192 × 8192 × 8192", 62.9, 95.5),
        ("Attention projection", 49.6, 52.9),
        ("MLP up", 45.8, 60.0),
        ("MLP down", 63.6, 83.9),
        ("Output head", 50.0, 59.2),
    ]
    y = [5.2, 3, 2, 1, 0]
    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.62))
    for (_, old, new), yi in zip(rows, y):
        ax.plot([old, new], [yi, yi], color=INK3, lw=1.4, zorder=1)
        ax.annotate(f"+{new - old:.1f}", (new, yi), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
    ms.dots(ax, [r[1] for r in rows], y, BEFORE)
    ms.dots(ax, [r[2] for r in rows], y, AFTER)
    ax.text(0.015, 3.75, "Training shapes", transform=ax.get_yaxis_transform(), fontsize=8.5,
            fontweight="bold", color=INK, va="center")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, 5.8)
    ax.set_xlim(40, 108)
    ax.set_xlabel("Matrix multiply throughput (TFLOPS)")
    ms.titles(ax, "PyTorch 2.14.1 runs every matrix multiply faster",
              key={"PyTorch 2.9.1": BEFORE, "PyTorch 2.14.1": AFTER})
    save(fig, "p1-upgrade")
    plt.close(fig)


# ---- Figure 5: measured time against the hardware limit, per operation ------------------------
SPEC_BW = 273e9          # bytes/s, NVIDIA's DGX Spark hardware page

# (m, k, n, calls per step) for every matmul in the step, RESULTS.md per-kernel tables (job 96)
MATMULS = [
    (65536, 512, 512, 32), (65536, 512, 1792, 16), (65536, 1792, 512, 8), (65536, 512, 4096, 1),
    (4096, 65536, 512, 1), (65536, 4096, 512, 1), (512, 65536, 1792, 8), (65536, 512, 1792, 8),
    (1792, 65536, 512, 16), (65536, 1792, 512, 16), (512, 65536, 512, 32), (65536, 512, 512, 32),
]
TOK, D, MLP, VOCAB, LAYERS = 65536, 512, 1792, 4096, 8
hid = TOK * D                                     # elements in one hidden-state tensor
qk_pair = 2 * 64 * 8 * 1024 * 1024 * 64 / 2       # one causal attention matmul, half the full one


def limits():
    """(label, FLOPs, bytes, measured ms, kind) per operation and training step.

    Bytes of the elementwise groups are the kernels' recorded tensor sizes (kernels.json). FLOPs of the
    elementwise groups are hand counts per element, with add, multiply, divide, exp and 1/sqrt as 1 each.
    """
    mm_flops = sum(2 * m * k * n * c for m, k, n, c in MATMULS)
    mm_bytes = sum(2 * (m * k + k * n + m * n) * c for m, k, n, c in MATMULS)
    return [
        ("Matrix multiplies", mm_flops, mm_bytes, 195.888, "matmul"),
        ("Residual add and RMSNorm", 17 * hid * (5 + 10), 16.129e9, 71.656, "memory"),
        # forward 2 causal matmuls and 4 tensors, backward 5 causal matmuls and 8 tensors
        ("Attention", LAYERS * 7 * qk_pair, LAYERS * 12 * hid * 2, 63.197, "attention"),
        ("SiLU gate", LAYERS * TOK * MLP * (5 + 11), 15.032e9, 62.376, "memory"),
        ("Rotary embedding", 2 * LAYERS * hid * (5 + 3), 7.155e9, 30.738, "memory"),
        ("Query/key norm backward", 14 * hid * 8, 4.727e9, 22.197, "memory"),
        ("Loss", TOK * VOCAB * 10, 4.833e9, 20.859, "memory"),
        ("Gradient cast to bf16", 0, 3.020e9, 12.196, "memory"),
        ("Query/key norm forward", 14 * hid * 2, 2.848e9, 11.416, "memory"),
    ]


def limits_figure():
    """The minimum is bytes / SPEC_BW. The arithmetic takes less time than that for every row."""
    rows = limits()
    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.78))
    y = np.arange(len(rows))[::-1]
    for yi, (label, flops, nbytes, measured, kind) in zip(y, rows):
        minimum = nbytes / SPEC_BW * 1e3
        print(f"{label:26s} {flops / 1e9:9.1f} GFLOP {nbytes / 1e9:6.2f} GB  "
              f"minimum {minimum:6.1f} ms  measured {measured:6.1f} ms  {minimum / measured:.0%}")
        ax.barh(yi, measured, color=color[kind], height=0.62, alpha=0.4, lw=0)
        ax.barh(yi, minimum, color=color[kind], height=0.62, lw=0)
        ax.annotate(f"{minimum / measured:.0%}", (measured, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
    for yi, alpha, text in ((2.4, 1, "Theoretical minimum"), (1.4, 0.4, "Extra time measured")):
        ax.barh(yi, 11, left=98, color=INK2, height=0.42, alpha=alpha, lw=0)
        ax.annotate(text, (109, yi), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 240)
    ax.set_xlabel("GPU time per training step (ms)")
    ms.titles(ax, "Attention is furthest from its limit")
    save(fig, "p1-limits")
    plt.close(fig)


# ---- Figure 7: projected run time, training and evaluation (jobs 21, 27 and 32) --------------
def projected_figure():
    rows = [  # (label, seconds per step, seconds per evaluation), RESULTS.md "Projected run time"
        ("PyTorch 2.9.1", 0.5783, 6.8771),
        ("PyTorch 2.14.1", 0.50013, 6.8685),
        ("PyTorch 2.14.1,\ncompiled evaluation", 0.50013, 2.698),
    ]
    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.45))
    y = np.arange(len(rows))[::-1]
    for yi, (_, step, ev) in zip(y, rows):
        train, evals = 9375 * step / 60, 100 * ev / 60
        print(f"train {train:.1f} + eval {evals:.1f} = {train + evals:.1f} min")
        ax.barh(yi, train, color=INK3, height=0.56, lw=0)
        ax.barh(yi, evals, left=train, color=ORANGE, height=0.56, lw=0)
        ax.annotate(f"{train + evals:.1f} (evals {evals:.1f})", (train + evals, yi), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 190)
    ax.set_xlabel("Projected time for a full run (minutes)")
    ms.titles(ax, "Two changes take 19 minutes off a run", key={"Training steps": INK3, "Evaluations": ORANGE})
    save(fig, "p1-projected")
    plt.close(fig)


# ---- Figures 2 and 3: the GB10 on paper, arithmetic and memory -------------------------------
# NVIDIA: Hot Chips 2025 slides (31 TFLOPS fp32, 1000 TOPS sparse fp4), GB10 whitepaper (48 SMs, 24 MiB L2),
# DGX Spark docs (273 GB/s), RTX Blackwell whitepaper (fp64 is 1/64 of fp32, fp16 and bf16 equal fp32,
# sparse is 2x dense, 256 KB of registers and 128 KB of L1 per SM).
def paper_figure(rows, title, xlabel, xlim, ticks, name, aspect, extra=None):
    """One dot per row on a log axis. Filled dots come from NVIDIA's numbers, hollow ones don't."""
    fig, ax = plt.subplots(figsize=figsize("blog", aspect=aspect))
    ys = np.arange(len(rows))[::-1]
    for y, (_, value, text, colour, official) in zip(ys, rows):
        ax.plot([xlim[0], value], [y, y], color=colour, lw=1.0, alpha=0.35, zorder=1)
        ax.plot([value], [y], "o", ms=6.5, mfc=colour if official else "white", mec=colour, mew=1.4, zorder=3)
        ax.annotate(text, (value, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    if extra:
        extra(ax, ys)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xticks(*ticks)
    ax.minorticks_off()
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    ms.titles(ax, title)
    save(fig, name)
    plt.close(fig)


def arithmetic_figure():
    rows = [
        ("Tensor cores, fp4", 500, "500", MATMUL, True),
        ("Tensor cores, fp8", 250, "~250", MATMUL, False),
        ("Tensor cores, bf16 or fp16", 250, "~250", MATMUL, False),
        ("CUDA cores, bf16 or fp16", 31, "31", MEMORY, True),
        ("CUDA cores, fp32", 31, "31", MEMORY, True),
        ("CUDA cores, fp64", 31 / 64, f"{31 / 64:.2f}", MEMORY, True),
    ]

    def measured(ax, ys):
        ax.plot([95.5], [ys[2]], "|", ms=11, mew=1.8, color=INK, zorder=4)
        ax.annotate("95.5 measured", (95.5, ys[2]), xytext=(-5, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=1))

    paper_figure(rows, "Tensor cores far outpace CUDA cores", "Peak throughput (TFLOPS, log scale)",
                 (0.2, 2500), ([1, 10, 100, 1000], ["1", "10", "100", "1,000"]), "p1-paper-arithmetic", 0.55, measured)


def memory_figure():
    registers = 31e12 / 2 * 4 * 4 / 1e12  # fused multiply-adds per second x 4 operands x 4 bytes, in TB/s
    rows = [
        ("Registers, 12 MiB", registers, f"~{registers:.0f} TB/s", MEMORY, False),
        ("L1 and shared, 6 MiB", 10.8, "~10.8 TB/s", MEMORY, False),
        ("L2 cache, 24 MiB", 2.0, "2.0 TB/s", MEMORY, False),
        ("Main memory, 128 GB", 0.273, "273 GB/s", MEMORY, True),
    ]
    print(f"over main memory: registers {registers / 0.273:.0f}x, L1 {10.8 / 0.273:.0f}x, L2 {2 / 0.273:.1f}x")
    paper_figure(rows, "Each level further from the cores is much slower", "Bandwidth (TB/s, log scale)",
                 (0.1, 2500), ([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"]), "p1-paper-memory", 0.42)


limits_figure()
upgrade_figure()
projected_figure()
arithmetic_figure()
memory_figure()
print("ok")
