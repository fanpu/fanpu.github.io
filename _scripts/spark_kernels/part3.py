"""Figures for Part 3, Epilogue Fusion.

p3-epilogue.gif: one program of the fused gate and up kernel (training/fast_ops.py,
`_gate_up_tiles` and `_gated_fwd_kernel` at commit 27cfa80). The 16 steps of the K loop are
real (K = 512, BK = 32). Tile sizes on screen are illustrative.

p3-bytes: bytes of the 65,536 x 1,792 bf16 intermediates (g, u, h, dh, dg, du) read plus
written per MLP layer, calculated. Weights and x are not counted.
"""
import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from mlstyle import figsize
from mlstyle import mpl as ms
from PIL import Image

from style import AFTER, BEFORE, INK, INK2, INK3, MATMUL, MEMORY, OUT, save

ms.use("blog")

K_STEPS = 512 // 32
W_IN, H_IN, DPI = 4.8, 3.05, 150


def mix(c, t):
    """Blend colour c with white, t = 0 white, t = 1 full colour."""
    c = np.array(to_rgb(c))
    return tuple(1 - t * (1 - c))


def strip(ax, x0, y0, w, h, n, horizontal, step):
    """A strip of n chunks along K, chunk `step` (1-based) current, earlier ones done."""
    for i in range(n):
        if horizontal:
            r = (x0 + i * w / n, y0, w / n, h)
        else:
            r = (x0, y0 + h - (i + 1) * h / n, w, h / n)
        if step and i + 1 == step:
            fc = MATMUL
        elif step and i + 1 < step:
            fc = mix(MATMUL, 0.22)
        else:
            fc = "white"
        ax.add_patch(Rectangle(r[:2], r[2], r[3], fc=fc, ec=INK3, lw=0.4))


def tile(ax, x0, y0, w, h, t, label, alpha=1.0):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=mix(MATMUL, t), ec=INK2, lw=0.8, alpha=alpha))
    if label:
        ax.text(x0 + w / 2, y0 + h / 2, label, ha="center", va="center", fontsize=9,
                color="white" if t > 0.55 else INK, alpha=alpha)


def arrow(ax, a, b, color, lw=1.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def grab(fig):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, durations, name):
    # One shared palette so the tile colours don't flicker between frames.
    # Large swatches of the key colours keep them in the palette even though they cover few pixels.
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, h * 5), "white")
    for i, f in enumerate([frames[0], frames[len(frames) // 2], frames[-2], frames[-1]]):
        sheet.paste(f, (0, i * h))
    for i, c in enumerate([MATMUL, MEMORY, INK, INK2, INK3]):
        sheet.paste(Image.new("RGB", (120, h), tuple(int(255 * v) for v in to_rgb(c))), (i * 120, 4 * h))
    pal = sheet.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    rgb = pal.getpalette()
    white = max(range(len(rgb) // 3), key=lambda k: sum(rgb[3 * k:3 * k + 3]))
    rgb[3 * white:3 * white + 3] = [255, 255, 255]
    pal.putpalette(rgb)
    pframes = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    pframes[0].save(OUT / f"{name}.gif", save_all=True, append_images=pframes[1:],
                    duration=durations, loop=0, optimize=True)


# ---- Figure 1: GIF of a plain matrix multiply, one program and its tile ----------------------
def matmul_frame(phase, step=0):
    """C is 4 x 5 tiles and K has 8 steps, both illustrative. Tiles and slices keep their real proportions."""
    n, u = 8, 4                                # steps along K, axes units per 64 rows or columns
    ax0, cx0, y0, by0 = 6, 34, 5, 41           # left of A, left of C and B, bottom of A and C, bottom of B
    row, col = 1, 2                            # the tile this program owns, row counted from the top
    ty, tx = y0 + (3 - row) * 2 * u, cx0 + col * u
    fig = plt.figure(figsize=(W_IN, 3.75))
    ax = fig.add_axes([0.02, 0.0, 0.96, 0.83])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 67.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.03, 0.96, "A matrix multiply builds its output tile by tile", fontsize=10.5, fontweight="bold",
             color=INK, va="top")
    fig.text(0.03, 0.895, {
        "start": "C is split into tiles. One program computes the outlined one.",
        "loop": f"Loop along K, step {step} of {n}: multiply two slices, add to the sum",
        "epilogue": "Epilogue: round the finished sum to bf16, still in registers",
        "write": "Write the finished tile to memory",
        "all": "The other programs fill in the other tiles the same way",
    }[phase], fontsize=8.5, color=INK2, va="top")

    for r in range(4):
        for k in range(n):
            mine = r == row and phase == "loop"
            fc = MATMUL if mine and k + 1 == step else mix(MATMUL, 0.22) if mine and k + 1 < step else "white"
            ax.add_patch(Rectangle((ax0 + k * 3, y0 + (3 - r) * 2 * u), 3, 2 * u, fc=fc, ec=INK3, lw=0.4))
    for c in range(5):
        for k in range(n):
            mine = c == col and phase == "loop"
            fc = MATMUL if mine and k + 1 == step else mix(MATMUL, 0.22) if mine and k + 1 < step else "white"
            ax.add_patch(Rectangle((cx0 + c * u, by0 + (n - 1 - k) * 3), u, 3, fc=fc, ec=INK3, lw=0.4))
        for r in range(4):
            full = phase == "all" or (phase == "write" and (r, c) == (row, col))
            ax.add_patch(Rectangle((cx0 + c * u, y0 + (3 - r) * 2 * u), u, 2 * u, fc=MATMUL if full else "white",
                                   ec="white" if full else INK3, lw=0.4))
    ax.add_patch(Rectangle((ax0, ty), 3 * n, 2 * u, fc="none", ec=INK, lw=1.0))
    ax.add_patch(Rectangle((tx, by0), u, 3 * n, fc="none", ec=INK, lw=1.0))
    ax.add_patch(Rectangle((tx, ty), u, 2 * u, fc="none", ec=INK, lw=1.4))
    ax.text(ax0 + 1.5 * n, y0 + 8 * u + 1, "$A$", ha="center", va="bottom", fontsize=10, color=INK)
    ax.text(cx0 - 1.5, by0 + 1.5 * n, "$B$", ha="right", va="center", fontsize=10, color=INK)
    ax.text(cx0 + 2.5 * u, y0 - 1, "$C$", ha="center", va="top", fontsize=10, color=INK)
    ax.text(ax0 + 1.5 * n, y0 - 1, "$K$ →", ha="center", va="top", fontsize=8, color=INK2)

    # The program's registers, at twice the scale of the matrices.
    ax.add_patch(FancyBboxPatch((63, 12), 34, 51, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=INK3,
                                lw=0.8, ls=(0, (3, 2))))
    ax.text(80, 60.5, "Registers of one program", ha="center", va="top", fontsize=7.5, color=INK2)
    live = phase == "loop"
    ec, tc = (INK2, INK) if live else (mix(INK3, 0.5), mix(INK3, 0.6))
    ax.add_patch(Rectangle((68, 39), 4, 16, fc=MATMUL if live else "white", ec=ec, lw=0.8))
    ax.text(77, 47, "×", ha="center", va="center", fontsize=11, color=tc)
    ax.add_patch(Rectangle((82, 45), 8, 4, fc=MATMUL if live else "white", ec=ec, lw=0.8))
    ax.text(70, 38, "128 × 32", ha="center", va="top", fontsize=7, color=tc)
    ax.text(86, 44, "32 × 64", ha="center", va="top", fontsize=7, color=tc)
    if live:
        arrow(ax, (77, 38.5), (77, 32), INK2, 1.0)
        ax.text(78.5, 35.5, "add", ha="left", va="center", fontsize=7.5, color=INK2)
    done = step / n if live else 0 if phase == "start" else 1
    tile(ax, 73, 15, 8, 16, 0.08 + 0.92 * done, "", 0.35 if phase == "all" else 1.0)
    ax.text(82.5, 23, {"start": "sum = 0", "loop": "running\nsum,\nfloat32"}.get(phase, "finished\ntile,\nbf16"),
            ha="left", va="center", fontsize=7.5, color=INK2, linespacing=1.2)
    if phase == "write":
        arrow(ax, (72.6, 23), (tx + u + 0.4, ty + u), MEMORY, 1.8)
    return grab(fig)


steps = range(1, 9)
matmul_frames = ([matmul_frame("start")] + [matmul_frame("loop", k) for k in steps]
                 + [matmul_frame(p) for p in ("epilogue", "write", "all")])
save_gif(matmul_frames, [2200] + [500] * 7 + [900, 2200, 2000, 2600], "p3-matmul")


# ---- Figure 2: the SwiGLU MLP as compiled, boxes drawn to time (job 96) ----------------------
def swiglu():
    gate, silu, down = 32.10 / 16, 23.352 / 8, 14.65 / 8    # ms per call, results/compiled_kernels (job 96)
    ms_h, gap = 7.6, 9.5                                     # axes units per ms, arrow length
    print(f"swiglu ms per call: gate and up {gate:.2f}, silu {silu:.2f}, down {down:.2f}")
    y1 = 13.5
    y2 = y1 + gate * ms_h + gap
    y3 = y2 + silu * ms_h + gap
    top = y3 + down * ms_h
    height = top + gap + 1
    fig = plt.figure(figsize=(W_IN, W_IN * height / 100 + 0.35))
    ax = fig.add_axes([0, 0, 1, W_IN * height / 100 / (W_IN * height / 100 + 0.35)])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.text(0.5, 0.985, "The SiLU gate is the slowest kernel in the MLP", fontsize=10.5, fontweight="bold",
             color=INK, ha="center", va="top")

    def box(xc, y, w, t, name, colour):
        h = t * ms_h
        ax.add_patch(FancyBboxPatch((xc - w / 2, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=mix(colour, 0.25), ec=INK, lw=1.2))
        ax.text(xc, y + h / 2, f"{name}\n{t:.2f} ms", ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.4)

    def label(x, y, text, ha="left"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=8, color=INK2)

    cx, lx, rx, w = 50, 32, 68, 32
    ax.add_patch(FancyBboxPatch((8, y1 - 2.5), 84, y2 + silu * ms_h - y1 + 5, zorder=0,
                                boxstyle="round,pad=0,rounding_size=2", fc=mix(INK3, 0.12), ec=INK2, lw=0.9,
                                ls=(0, (4, 2))))
    ax.text(10.5, y2 + silu * ms_h - 0.5, "This post\nmakes these\none kernel", ha="left", va="top", fontsize=7.5,
            color=INK2, linespacing=1.25)
    box(lx, y1, w, gate, r"$g = x\,W_{\mathrm{gate}}$", MATMUL)
    box(rx, y1, w, gate, r"$u = x\,W_{\mathrm{up}}$", MATMUL)
    box(cx, y2, 40, silu, r"$h = \mathrm{silu}(g) \odot u$", MEMORY)
    box(cx, y3, 40, down, r"$h\,W_{\mathrm{down}}$", MATMUL)

    ax.plot([cx, cx], [3.5, 7], color=INK, lw=1.2)
    ax.plot([lx, rx], [7, 7], color=INK, lw=1.2)
    label(cx + 2, 3.6, "$x$, 64 MiB")
    for x in (lx, rx):
        arrow(ax, (x, 7), (x, y1 - 0.2), INK)
    arrow(ax, (38, y1 + gate * ms_h), (38, y2 - 0.2), INK)
    arrow(ax, (62, y1 + gate * ms_h), (62, y2 - 0.2), INK)
    label(36, y2 - gap / 2, "$g$, 224 MiB", "right")
    label(64, y2 - gap / 2, "$u$, 224 MiB")
    arrow(ax, (cx, y2 + silu * ms_h), (cx, y3 - 0.2), INK)
    label(cx + 2, y3 - gap / 2 + 1.2, "$h$, 224 MiB")
    arrow(ax, (cx, top), (cx, top + gap - 1), INK)
    label(cx + 2, top + gap / 2, "output, 64 MiB")
    save(fig, "p3-swiglu")
    plt.close(fig)


swiglu()

# ---- Figure 3: GIF of one output tile through the K loop and the epilogue ------------------
GX, HX, UX, TW = 46, 57.5, 69, 6     # gate tile, h tile, up tile x positions, tile width
TY, TH = 19, 8                       # tile row y and height
SY, SH = 31, 21                      # weight strips y and height


def frame(phase, step=0):
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0.02, 0.0, 0.96, 0.79])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.03, 0.95, "The SiLU gate runs on the tile before it is written", fontsize=10.5,
             fontweight="bold", color=INK, va="top")
    sub = {
        "start": "One program computes a 128 × 64 tile of g and of u",
        "loop": f"K loop, step {step} of {K_STEPS}: add 32 more columns of x into both tiles",
        "epilogue": "Epilogue: compute h = silu(g) · u in registers",
        "write": "Write h to memory. Without gradients, g and u are never stored.",
    }[phase]
    fig.text(0.03, 0.875, sub, fontsize=8.5, color=INK2, va="top")

    done = step / K_STEPS if phase == "loop" else (0 if phase == "start" else 1)
    cur = step if phase == "loop" else 0

    # Inputs: x rows across K, weight columns down K.
    strip(ax, 17, TY, 22, TH, K_STEPS, True, cur)
    ax.text(28, TY + TH + 1.2, "$x$", ha="center", va="bottom", fontsize=9, color=INK)
    strip(ax, GX, SY, TW, SH, K_STEPS, False, cur)
    strip(ax, UX, SY, TW, SH, K_STEPS, False, cur)
    ax.text(GX + TW / 2, SY + SH + 1, r"$W_{\mathrm{gate}}$", ha="center", va="bottom", fontsize=9,
            color=INK)
    ax.text(UX + TW / 2, SY + SH + 1, r"$W_{\mathrm{up}}$", ha="center", va="bottom", fontsize=9,
            color=INK)

    # Registers of one program.
    ax.add_patch(FancyBboxPatch((GX - 2.5, TY - 4.6), UX + TW - GX + 5, TH + 7.2,
                                boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=INK3,
                                lw=0.8, ls=(0, (3, 2))))
    ax.text(GX - 1.6, TY - 3.6, "Registers", ha="left", va="bottom", fontsize=7.5, color=INK2)

    fade = 0.35 if phase == "write" else 1.0
    tile(ax, GX, TY, TW, TH, 0.12 + 0.88 * done, "$g$", fade)
    tile(ax, UX, TY, TW, TH, 0.12 + 0.88 * done, "$u$", fade)

    if phase in ("epilogue", "write"):
        tile(ax, HX, TY, TW, TH, 1.0, "$h$")
        arrow(ax, (GX + TW + 0.3, TY + TH / 2), (HX - 0.3, TY + TH / 2), INK2, 1.0)
        arrow(ax, (UX - 0.3, TY + TH / 2), (HX + TW + 0.3, TY + TH / 2), INK2, 1.0)

    # Memory.
    ax.add_patch(FancyBboxPatch((2, 1.5), 96, 7.5, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=mix(INK3, 0.12), ec=INK3, lw=0.8))
    ax.text(4, 5.25, "Memory", ha="left", va="center", fontsize=8, color=INK2)
    if phase == "write":
        arrow(ax, (HX + TW / 2, TY - 0.3), (HX + TW / 2, 7.9), MEMORY, 1.8)
        ax.add_patch(Rectangle((HX, 2.6), TW, 5.3, fc=MATMUL, ec=INK2, lw=0.8))
        ax.text(HX + TW / 2, 5.25, "$h$", ha="center", va="center", fontsize=9, color="white")
        ax.text(HX + TW + 2, 5.25, "16 KiB in bf16", ha="left", va="center",
                fontsize=7.5, color=INK2)

    return grab(fig)


frames, durations = [], []
frames.append(frame("start"))
durations.append(1800)
for k in range(1, K_STEPS + 1):
    frames.append(frame("loop", k))
    durations.append(700 if k == K_STEPS else 230)
frames.append(frame("epilogue"))
durations.append(1800)
frames.append(frame("write"))
durations.append(2600)

save_gif(frames, durations, "p3-epilogue")
frames[-1].save(OUT / "p3-epilogue-final.webp", lossless=True)

# ---- Figure 4: bytes of the 224 MiB intermediates per MLP layer (calculated) ----------------
T = 65536 * 1792 * 2 / 2**20      # MiB per (65,536 x 1,792) bf16 tensor = 224
rows = [  # (label, tensors moved with separate kernels, with the fused kernel)
    # separate: matmuls write g, u, gate kernel reads g, u, writes h. Fused: writes g, u, h.
    ("Forward, training", 5, 3),
    # fused without gradients writes only h
    ("Forward, evaluation", 5, 1),
    # separate: matmul writes dh, gate backward reads dh, g, u, writes dg, du.
    # fused: reads g, u, writes dg, du
    ("Backward", 6, 4),
]
assert T == 224

fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.42))
y = np.arange(len(rows))[::-1]
h = 0.36
for yi, (_, a, b) in zip(y, rows):
    ax.barh(yi + h / 2, a * T, height=h, color=BEFORE)
    ax.barh(yi - h / 2, b * T, height=h, color=AFTER)
    for v, off in ((a * T, h / 2), (b * T, -h / 2)):
        ax.annotate(f"{v:,.0f}", (v, yi + off), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
ax.set_yticks(y, [r[0] for r in rows])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 1600)
ax.set_xlabel("MiB read plus written per MLP layer (calculated)")
ms.titles(ax, "Fusing the gate cuts traffic on the 224 MiB tensors",
          key={"Separate kernels": BEFORE, "Fused kernel": AFTER})
save(fig, "p3-bytes")
plt.close(fig)


# ---- Figure 5: where the merged QKV saving shows up in the profile (measured) ----------------
def qkv_waterfall():
    """GPU time per step, all on (job 162 dump) minus merged-qkv switched back (job 163 dump),
    from results/adopt_merged_qkv.md, "Where the time goes"."""
    parts = [  # (label, change in ms, colour)
        ("Backward matmuls", 101.531 - 109.438, MATMUL),
        ("Normalization backward", 57.278 - 63.009, MEMORY),
        ("Value gradient copy", 19.150 - 14.299, MEMORY),
        ("Forward matmuls", 38.293 - 39.341, MATMUL),
    ]
    total = 396.586 - 406.234
    parts.append(("Other kernels", total - sum(p[1] for p in parts), INK3))

    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.5))
    n = len(parts) + 1
    y = np.arange(n)[::-1]
    h = 0.62
    run = 0.0
    for yi, (_, d, c) in zip(y, parts):
        ax.barh(yi, d, left=run, height=h, color=c)
        end = run + d
        ax.plot([end, end], [yi - h / 2, yi - 1 + h / 2], color=INK3, lw=0.7)
        ax.annotate(f"{d:+.2f}".replace("-", "−"), (min(run, end), yi), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
        run = end
    ax.barh(y[-1], total, height=h, color=INK)
    ax.annotate(f"{total:.2f}".replace("-", "−"), (total, y[-1]), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [p[0] for p in parts] + ["All GPU kernels"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-16.5, 1.5)
    ax.set_xticks([-16, -12, -8, -4, 0])
    ax.set_xlabel("Change in GPU time per step (ms)")
    ms.titles(ax, "Most of the saving came in the backward pass")
    save(fig, "p3-qkv-profile")
    plt.close(fig)


# ---- Figure 6: step time saved by the three fusions in this post (measured) -----------------
def three_fusions():
    """Paired step-time savings in ms. Gate: job 155 (adopt_gated_mlp.md), one pair.
    Merged QKV: job 163 (adopt_merged_qkv.md), two pairs. Residual and RMSNorm in the down
    projection: jobs 387 and 388 (hill/README.md), one pair per seed."""
    rows = [  # (label, per-pair savings in ms)
        ("SiLU gate in\nthe MLP", [458.45 - 417.38]),
        ("Merged query,\nkey and value", [410.03 - 399.97, 410.75 - 400.22]),
        ("Residual add\nand RMSNorm", [307.53 - 303.84, 307.11 - 305.05]),
    ]
    bytes_ms = 7168 * 2**20 / 228e9 * 1e3   # Part 3's calculated estimate for the gate, 33 ms

    fig, ax = plt.subplots(figsize=figsize("blog", aspect=0.5))
    y = np.arange(len(rows))[::-1]
    h = 0.55
    for yi, (_, v) in zip(y, rows):
        m = float(np.mean(v))
        ax.barh(yi, m, height=h, color=MATMUL)
        ms.dots(ax, v, [yi] * len(v), INK)
        ax.annotate(f"{m:.1f} ms", (max(m, max(v)), yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    ax.plot([bytes_ms] * 2, [y[0] - h / 2 - 0.08, y[0] + h / 2 + 0.08], color=INK, lw=1.3,
            ls=(0, (2.5, 1.5)))
    ax.annotate(f"Calculated from bytes, {bytes_ms:.0f} ms", (bytes_ms, y[0] - h / 2 - 0.08),
                xytext=(0, -3), textcoords="offset points", ha="center", va="top", fontsize=7.5,
                color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 56)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Step time saved (ms)")
    ms.titles(ax, "The gate fusion saved the most by far")
    save(fig, "p3-three-fusions")
    plt.close(fig)


qkv_waterfall()
three_fusions()

print("ok", (OUT / "p3-epilogue.gif").stat().st_size)
