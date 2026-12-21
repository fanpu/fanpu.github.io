"""Figures for Part 2, Kernel Fusion.

Data: spark-llm-kernels RESULTS.md jobs 87, 88 and 91, and results/probes.md section 4 (job 108).

Figures 1, 2 and 3 are drawn in architecture.html.
"""
import matplotlib.pyplot as plt
from mlstyle import mpl as ms

from style import AFTER, BEFORE, DASH, GREY, INK, LINE, MEMORY, REST, SMALL, dots, names, note, save, strong


def liger_alone_vs_step():
    """Figure 4: Liger's RMSNorm against the compiled norm, alone (job 91) and in the step (jobs 87, 88)."""
    rows = [  # (label, compiled ms, Liger ms)
        ("Alone, bf16 input", 4.0266, 2.0311),
        ("Alone, float32 input", 5.8267, 3.7083),
        ("Training step", 504.43, 634.28),
    ]
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    ys = [2, 1, 0]
    for yi, (label, comp, lig) in zip(ys, rows):
        r = lig / comp
        ax.plot([1, r], [yi, yi], color=GREY, zorder=1)
        dots(ax, [1], [yi], BEFORE)
        dots(ax, [r], [yi], AFTER)
        text = f"{lig:.1f} vs {comp:.1f} ms" if comp > 100 else f"{lig:.2f} vs {comp:.2f} ms"
        if r > 1:   # start right of the dashed line
            note(ax, text, (1, yi), dx=5, dy=17)
        else:
            note(ax, text, ((1 + r) / 2, yi), dy=17, ha="center")
        print(f"{label}: ratio {r:.3f}")
    ax.axvline(1, color=INK, lw=LINE, ls=DASH, zorder=0)
    names(ax, ys, [r[0].replace(", ", ",\n") for r in rows])
    ax.set_xlim(0.35, 1.45)
    ax.set_ylim(-0.5, 2.75)
    ax.set_xlabel("Time with Liger ÷ time torch compiled")
    ms.titles(ax, "Faster alone, 26% slower in the training step",
              key=strong({"Torch compiled": BEFORE, "With Liger": AFTER}))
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

    shared = 501.2 - base_total
    print(f"shared {shared:.1f} ms")
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    bars = [
        (1.5, [(shared, "Rest of\nthe step", REST), (base_total, "Fused\nnorms", BEFORE)], 501.2),
        (0, [(shared, "Rest of\nthe step", REST), (liger_norm, "Liger's\nnorms", AFTER),
             (sum(fwd) + sum(bwd), "Adds, casts,\nsums, fills", MEMORY)], 635.0),
    ]
    for yi, segs, total in bars:
        x0 = 0
        for w, lab, col in segs:
            ax.barh(yi, w, left=x0, height=0.7, color=col)
            left = "casts" in lab        # wider than its bar, so it starts at the bar's left edge
            ax.text(x0 + (8 if left else w / 2), yi + 0.4, lab, ha="left" if left else "center", va="bottom", fontsize=SMALL)
            ax.text(x0 + w / 2, yi, f"{w:.0f}", ha="center", va="center")
            x0 += w
        note(ax, f"{total:.0f}", (x0, yi), dx=6, fontweight=600)
    names(ax, [1.5, 0], ["Torch\ncompiled", "With\nLiger"])
    ax.set_xlim(0, 740)
    ax.set_ylim(-0.6, 2.5)
    ax.set_xlabel("GPU time in one whole training step (ms)")
    ms.titles(ax, "Liger's norms are quick, the work they unfuse isn't")
    save(fig, "p2-liger-kernels")
    plt.close(fig)


liger_alone_vs_step()
liger_extra_kernels()
