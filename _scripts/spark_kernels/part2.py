"""Figures for Part 2, Kernel Fusion.

Data: spark-llm-kernels RESULTS.md "What the compiler generates for a step (job 96)" and
results/compiled_kernels/kernels.json for the compiled kernels, results/rotary_v2.md (job 160)
for the fused kernel.
"""
import io

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from mlstyle import mpl as ms
from PIL import Image

from style import AFTER, BEFORE, INK, INK2, INK3, MEMORY, OUT, save

ms.use("blog")

# ---- Figure 2 (GIF): bytes moved for one layer's q and k, as compiled vs fused --------------
# Sizes are real: one bf16 q or k tensor is 64*8*1024*64*2 bytes = 64 MiB, its float32 copy 128 MiB.
# The 2 MiB per-row rsqrt values and the 64-number norm weights are left out.
MIB_BF16, MIB_FP32 = 64, 128
assert 64 * 8 * 1024 * 64 * 2 == MIB_BF16 * 2**20

W, DPI = 4.8, 150
H = 4.5
RATE = 8          # MiB per frame, the same in both panels, so time is proportional to bytes
FRAME_MS = 50

# Memory slots, in axes units (x from 0 to 10). Width is proportional to bytes.
UNIT, GAP, X0 = 0.88, 0.2, 1.3
slots = {}
x = X0
for name, label, mib in [("q", "q in", 64), ("k", "k in", 64), ("qr", "rotated q", 128),
                         ("kr", "rotated k", 128), ("qo", "q out", 64), ("ko", "k out", 64)]:
    w = UNIT * mib / 64
    slots[name] = dict(x=x, w=w, label=label, mib=mib)
    x += w + GAP
X1 = x - GAP

# Each kernel: (label, reads, writes). Order follows the compiled forward code of layers 1 to 7.
compiled = [("Kernel 1 of 4: rotate q, sum of squares", ["q"], ["qr"]),
            ("Kernel 2 of 4: rotate k, sum of squares", ["k"], ["kr"]),
            ("Kernel 3 of 4: scale q, cast to bf16", ["qr"], ["qo"]),
            ("Kernel 4 of 4: scale k, cast to bf16", ["kr"], ["ko"])]
fused = [("One kernel: rotate, normalize, cast q and k", ["q", "k"], ["qo", "ko"])]


def schedule(kernels):
    """List of transfer events (start MiB, end MiB, kind, slot names, kernel label) on a shared byte clock."""
    t, ev = 0, []
    for label, reads, writes in kernels:
        for kind, names in (("read", reads), ("write", writes)):
            mib = sum(slots[n]["mib"] for n in names)
            ev.append((t, t + mib, kind, names, label))
            t += mib
    return ev, t


ev_c, total_c = schedule(compiled)
ev_f, total_f = schedule(fused)
assert (total_c, total_f) == (768, 256)

# Vertical layout in axes units (y from 0 to 100, top is 100).
PANELS = [dict(name="As compiled by torch.compile", ev=ev_c, total=total_c, bar=BEFORE, top=87),
          dict(name="Fused into one kernel", ev=ev_f, total=total_f, bar=AFTER, top=44)]
MEM_H, CHIP_H = 8.5, 12.0
CHIP_X0, CHIP_X1 = 2.6, 8.9


def geometry(p):
    top = p["top"]
    return dict(head=top, mem0=top - 4 - MEM_H, mem1=top - 4,
                chip0=top - 31.5, chip1=top - 31.5 + CHIP_H, bar=top - 36)


def draw_block(ax, x, y, w, h, fill, edge, label=None, dashed=False, alpha=1.0, txt=INK):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=0.8, alpha=alpha,
                           ls=(0, (2.5, 1.8)) if dashed else "-", zorder=3))
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7, color=txt, zorder=4)


def frame(clock):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(5, 100)
    ax.axis("off")
    fig.text(0.5, 0.975, "Fusing rotary and the q/k norm moves a third of the bytes", ha="center",
             va="top", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.5, 0.932, "One layer's forward pass. Block width is size: 64 MiB in bf16, 128 MiB in float32.",
             ha="center", va="top", fontsize=8, color=INK2)
    bh = MEM_H - 2.4
    for p in PANELS:
        g = geometry(p)
        moved = min(clock, p["total"])
        ax.text(0.15, g["head"], p["name"], ha="left", va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(9.85, g["head"], f"{moved:.0f} MiB moved", ha="right", va="center", fontsize=9, color=INK)
        # memory strip and chip box
        ax.add_patch(FancyBboxPatch((X0 - 0.12, g["mem0"]), X1 - X0 + 0.24, MEM_H,
                                    boxstyle="round,pad=0,rounding_size=0.15", facecolor="#f2f3f5",
                                    edgecolor=INK3, lw=0.7, zorder=1))
        ax.text(X0 - 0.3, (g["mem0"] + g["mem1"]) / 2, "Memory", ha="right", va="center", fontsize=8, color=INK2)
        ax.add_patch(FancyBboxPatch((CHIP_X0, g["chip0"]), CHIP_X1 - CHIP_X0, CHIP_H,
                                    boxstyle="round,pad=0,rounding_size=0.15", facecolor="white",
                                    edgecolor=INK, lw=0.9, zorder=1))
        ax.text(CHIP_X0 - 0.2, (g["chip0"] + g["chip1"]) / 2, "Chip", ha="right", va="center", fontsize=8, color=INK2)
        # what each slot holds at this point
        written = {n for (s, e, kind, names, _) in p["ev"] if kind == "write" and clock >= e for n in names}
        all_written = {n for (_, _, kind, names, _) in p["ev"] if kind == "write" for n in names}
        by = g["mem0"] + 1.2
        for n, s in slots.items():
            if n in ("q", "k") or n in written:
                draw_block(ax, s["x"], by, s["w"], bh, "white", INK2, s["label"])
            elif n in all_written:
                draw_block(ax, s["x"], by, s["w"], bh, "none", INK3, None, dashed=True)
            else:
                draw_block(ax, s["x"], by, s["w"], bh, "none", INK3, "never written", dashed=True, txt=INK3)
        # current kernel and moving blocks
        active = [e for e in p["ev"] if e[0] <= clock < e[1]]
        chip_mid = g["chip0"] + 2.3
        if active:
            s0, s1, kind, names, label = active[0]
            ax.text((CHIP_X0 + CHIP_X1) / 2, chip_mid, label, ha="center", va="center", fontsize=7.5, color=INK)
            f = (clock - s0) / (s1 - s0)
            for i, n in enumerate(names):
                s = slots[n]
                dx = (i - (len(names) - 1) / 2) * 1.1
                cx = (CHIP_X0 + CHIP_X1) / 2 + dx - s["w"] / 2
                cy = g["chip0"] + 4.6
                a, b = ((s["x"], by), (cx, cy)) if kind == "read" else ((cx, cy), (s["x"], by))
                px, py = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
                draw_block(ax, px, py, s["w"], bh, MEMORY, MEMORY, None, alpha=0.9)
        else:
            done = clock >= p["total"]
            ax.text((CHIP_X0 + CHIP_X1) / 2, chip_mid, "Done" if done else "Ready",
                    ha="center", va="center", fontsize=7.5, color=INK2)
        # running byte bar on a shared scale (768 MiB is the full width)
        ax.add_patch(Rectangle((X0 - 0.12, g["bar"]), (X1 - X0 + 0.24), 2.2, facecolor="#f2f3f5",
                               edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((X0 - 0.12, g["bar"]), (X1 - X0 + 0.24) * moved / 768, 2.2,
                               facecolor=p["bar"], edgecolor="none", zorder=2))
        ax.text(X0 - 0.3, g["bar"] + 1.1, "Bytes", ha="right", va="center", fontsize=8, color=INK2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


clocks = list(range(0, total_c + RATE, RATE))
frames = [frame(c) for c in clocks]
durations = [FRAME_MS] * len(frames)
durations[0], durations[-1] = 1800, 3000
# Hold where the fused panel finishes, so the reader sees 256 against the running count.
i_f = clocks.index(total_f)
durations[i_f] = 900
pal = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
pal[0].save(OUT / "p2-fusion-bytes.gif", save_all=True, append_images=pal[1:], duration=durations,
            loop=0, optimize=True, disposal=1)
frames[-1].save(OUT / "p2-fusion-bytes-final.webp", lossless=True, method=6)
frames[-1].save(OUT / "p2-fusion-bytes-final.png")

# ---- Figure 3: measured kernel time for one layer's q and k forward ------------------------
# Means per call. Job 96: _8 (rotate, sum of squares) 11.988 ms over 14 calls, _9 (scale, cast)
# 11.4164 ms over 14 calls. Job 160: first fused kernel 13.44 ms and final 9.63 ms over 8 calls.
rot, scl = 11.988 / 14, 11.4164 / 14
rows = [  # (label, segments [(ms, segment label)], MB per layer, colour)
    ("As compiled", [(rot, "rotate q"), (rot, "rotate k"), (scl, "scale q"), (scl, "scale k")],
     2 * (203.423872 + 203.424), BEFORE),
    ("Fused, first version", [(13.44 / 8, "")], 306.2, AFTER),
    ("Fused, float32 epsilon", [(9.63 / 8, "")], 272.6, AFTER),
]
fig, ax = plt.subplots(figsize=(4.8, 2.05))
for yi, (label, segs, mb, col) in zip([2, 1, 0], rows):
    x0 = 0
    for d, seg in segs:
        ax.barh(yi, d, left=x0, height=0.56, color=col, edgecolor="white", lw=1.2)
        if seg:
            ax.text(x0 + d / 2, yi, seg, ha="center", va="center", fontsize=7, color=INK)
        x0 += d
    ax.annotate(f"{x0:.2f} ms, {mb:.0f} MB", (x0, yi), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK2)
ax.set_yticks([2, 1, 0], [r[0] for r in rows])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 5.0)
ax.set_ylim(-0.6, 2.6)
ax.set_xlabel("GPU time for one layer's query and key forward (ms)")
ms.titles(ax, "The fused kernel cuts 3.3 ms to 1.2 ms")
save(fig, "p2-layer-forward")
plt.close(fig)
print("frames", len(frames), "gif bytes", (OUT / "p2-fusion-bytes.gif").stat().st_size)


def liger_alone_vs_step():
    """Figure 4: Liger's RMSNorm against the compiled norm, alone (job 91) and in the step (jobs 87, 88)."""
    rows = [  # (label, compiled ms, Liger ms)
        ("Alone, bf16 input", 4.0266, 2.0311),
        ("Alone, float32 input", 5.8267, 3.7083),
        ("Training step", 504.43, 634.28),
    ]
    fig, ax = plt.subplots(figsize=(4.8, 2.1))
    ys = [2, 1, 0]
    for yi, (label, comp, lig) in zip(ys, rows):
        r = lig / comp
        ax.plot([1, r], [yi, yi], color=INK3, lw=1.0, zorder=1)
        ms.dots(ax, [1], [yi], BEFORE)
        ms.dots(ax, [r], [yi], AFTER)
        ax.annotate(f"{lig:.1f} vs {comp:.1f} ms" if comp > 100 else f"{lig:.2f} vs {comp:.2f} ms",
                    (max(1, r), yi), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
        print(f"{label}: ratio {r:.3f}")
    ax.axvline(1, color=INK3, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.4, 1.95)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Time with Liger ÷ time as compiled")
    ms.titles(ax, "Faster alone, 26% slower in the training step",
              key={"As compiled": BEFORE, "With Liger": AFTER})
    save(fig, "p2-liger-alone-vs-step")
    plt.close(fig)


def liger_extra_kernels():
    """Figure 5: GPU time per step in the kernels that differ between the baseline and Liger steps (job 108).

    results/probes.md section 4 lists the kernels only the Liger step has (gross). The baseline-only kernels
    are the difference: GPU time 635.0 - 501.2 ms and kernel count (241 + 407) - (180 + 355).
    """
    liger_norm, liger_norm_n = 102.3, 66
    fwd = [22.2, 14.0, 13.4, 4.8]            # residual adds, hidden-norm casts, q/k-norm casts, clones
    fwd_n = [16, 17, 16, 8]
    bwd = [22.6, 34.1, 34.3, 5.0]            # zero fills, float32 casts, gradient sums, copies
    bwd_n = [33, 33, 15, 8]
    liger_total = liger_norm + sum(fwd) + sum(bwd)
    liger_n = liger_norm_n + sum(fwd_n) + sum(bwd_n)
    base_total = liger_total - (635.0 - 501.2)
    base_n = liger_n - ((241 + 407) - (180 + 355))
    print(f"fwd {sum(fwd):.1f} ms/{sum(fwd_n)}, bwd {sum(bwd):.1f} ms/{sum(bwd_n)}, liger {liger_total:.1f} ms/"
          f"{liger_n}, baseline-only {base_total:.1f} ms/{base_n}, extras {sum(fwd) + sum(bwd):.1f}")

    shared, SAME = 501.2 - base_total, "#e4e6ea"
    print(f"shared {shared:.1f} ms")
    fig, ax = plt.subplots(figsize=(4.8, 2.3))
    bars = [
        (1, [(shared, "Rest of the step", SAME), (base_total, "Fused\nnorms", BEFORE)], 501.2),
        (0, [(shared, "Rest of the step", SAME), (liger_norm, "Liger's\nnorms", AFTER),
             (sum(fwd) + sum(bwd), "Adds, casts,\nsums, fills", MEMORY)], 635.0),
    ]
    for yi, segs, total in bars:
        x0 = 0
        for w, lab, col in segs:
            ax.barh(yi, w, left=x0, height=0.72, color=col, edgecolor="white", lw=1.2)
            ax.text(x0 + w / 2, yi, f"{lab}\n{w:.0f}", ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.15)
            x0 += w
        ax.annotate(f"{total:.0f} ms", (x0, yi), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    ax.set_yticks([1, 0], ["As compiled", "With Liger"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 740)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("GPU time in one whole training step (ms)")
    ms.titles(ax, "Liger's norms are quick, the work they unfuse isn't")
    save(fig, "p2-liger-kernels")
    plt.close(fig)


def split_kernels():
    """Figure 1: the two kernels Inductor made per tensor in layers 1 to 7, forward and backward.

    Tensor sizes, dtypes and times are from results/compiled_kernels/kernels.json (job 96). Times are the mean
    per call, over 14 calls per step for each kernel except the backward rotary one, which has 15.
    The 2 MiB of norm scales is left out.
    """
    first, second = 11.988 / 14, 11.4164 / 14
    norm_bwd, rot_bwd = 22.1968 / 14, 12.2668 / 15
    x0, x1, gap = 0.45, 9.55, 0.2
    u = 1.36                                          # axes units per 64 MiB
    ms_w = (x1 - x0 - gap) / (norm_bwd + rot_bwd)     # axes units per millisecond, shared by both panels
    f_end = x0 + ms_w * (first + second) + gap
    g_f, g_b = (f_end - x0 - 4 * u) / 2, (x1 - x0 - 6 * u) / 3
    rq_f, rg_b = x0 + u + g_f, x0 + u + g_b
    sv_b = rg_b + 2 * u + g_b
    panels = [
        dict(top=97, name="Forward pass", total=f"384 MiB moved in {first + second:.2f} ms", end=f_end,
             blocks=[(x0, 1, "q in", False), (rq_f, 2, "rotated q", True), (f_end - u, 1, "q out", False)],
             boxes=[(x0, first, "First kernel", "rotate q,\nfind the norm's scale"),
                    (x0 + ms_w * first + gap, second, "Second kernel", "multiply by scale and\nweight, cast to bf16")],
             arrows=[(x0 + u / 2, "read", False), (rq_f + u / 2, "write", True),
                     (rq_f + 1.5 * u, "read", True), (f_end - u / 2, "write", False)]),
        dict(top=46, name="Backward pass", total=f"512 MiB moved in {norm_bwd + rot_bwd:.2f} ms", end=x1,
             blocks=[(x0, 1, "q in\ngradient", False), (rg_b, 2, "rotated q\ngradient", True),
                     (sv_b, 2, "rotated q,\nsaved from forward", True), (x1 - u, 1, "q out\ngradient", False)],
             boxes=[(x0, rot_bwd, "Rotary kernel", "undo the rotation,\ncast to bf16"),
                    (x0 + ms_w * rot_bwd + gap, norm_bwd, "Norm kernel",
                     "turn the gradient of q out\ninto the gradient of rotated q")],
             arrows=[(x0 + u / 2, "write", False), (rg_b + u / 2, "read", True), (rg_b + 1.5 * u, "write", True),
                     (sv_b + u, "read", True), (x1 - u / 2, "read", False)]),
    ]
    fig = plt.figure(figsize=(4.8, 4.5))
    ax = fig.add_axes([0, 0, 1, 0.89])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.text(0.5, 0.98, "The split sends float32 tensors out and back", ha="center", va="top", fontsize=11.5,
             fontweight="bold", color=INK)
    fig.text(0.5, 0.932, "One query tensor. Tensors are drawn to size, and kernels to the time they take.",
             ha="center", va="top", fontsize=8, color=INK2)
    for p in panels:
        top = p["top"]
        strip, box = top - 17, top - 41
        ax.text(x0 - 0.2, top, p["name"], ha="left", va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(x1 + 0.2, top, p["total"], ha="right", va="center", fontsize=9, color=INK)
        ax.add_patch(FancyBboxPatch((x0 - 0.2, strip), p["end"] - x0 + 0.4, 13,
                                    boxstyle="round,pad=0,rounding_size=0.15",
                                    facecolor="#f2f3f5", edgecolor=INK3, lw=0.7, zorder=1))
        if p["end"] < x1:
            ax.text(p["end"] + 0.4, strip + 6.5, "Memory", ha="left", va="center", fontsize=8, color=INK2)
            ax.text(p["end"] + 0.4, box + 6.5, "Kernels", ha="left", va="center", fontsize=8, color=INK2)
        for x, n, label, hot in p["blocks"]:
            ax.add_patch(Rectangle((x, strip + 1.8), n * u, 9.4, facecolor="white", edgecolor=MEMORY if hot else INK2,
                                   lw=1.4 if hot else 0.8, zorder=3))
            ax.text(x + n * u / 2, strip + 6.5, label, ha="center", va="center", fontsize=7, color=INK,
                    linespacing=1.15, zorder=4)
        for x, t, name, what in p["boxes"]:
            w = ms_w * t
            ax.add_patch(FancyBboxPatch((x, box), w, 13, boxstyle="round,pad=0,rounding_size=0.15",
                                        facecolor="white", edgecolor=INK, lw=0.9, zorder=1))
            ax.text(x + w / 2, box + 10.4, f"{name}, {t:.2f} ms", ha="center", va="center", fontsize=7.5,
                    fontweight="bold", color=INK)
            ax.text(x + w / 2, box + 4.7, what, ha="center", va="center", fontsize=7, color=INK, linespacing=1.15)
        for x, kind, hot in p["arrows"]:
            ends = [(x, strip + 1.4), (x, box + 13.3)]
            tail, head = ends if kind == "read" else ends[::-1]
            col = MEMORY if hot else INK2
            ax.annotate("", head, tail, zorder=5, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6 if hot else 1.0,
                                                                  shrinkA=0, shrinkB=0, mutation_scale=9))
            ax.text(x + 0.13, (strip + box + 13) / 2, kind, ha="left", va="center", fontsize=7, color=col)
    save(fig, "p2-split-kernels")
    plt.close(fig)


liger_alone_vs_step()
liger_extra_kernels()
split_kernels()
