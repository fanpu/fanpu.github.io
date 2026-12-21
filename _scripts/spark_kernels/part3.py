"""Figures for Part 3, Epilogue Fusion.

p3-epilogue.gif: one program of the fused gate and up kernel (training/fast_ops.py,
`_gate_up_tiles` and `_gated_fwd_kernel` at commit 27cfa80). The 16 steps of the K loop are
real (K = 512, BK = 32). Tile sizes on screen are illustrative.

p3-epilogue-bwd.gif: one program of the fused backward kernel (`_gated_bwd_kernel`), same rules.

p3-bytes: reads and writes of the 65,536 x 1,792 bf16 intermediates (g, u, h, dh, dg, du)
per MLP layer, calculated. Weights and x are not counted.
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
        "write": "Write h to memory, and g and u for the backward pass",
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
    ax.text(UX + TW + 4, TY + TH / 2, "Registers", ha="left", va="center", fontsize=7.5, color=INK2)

    tile(ax, GX, TY, TW, TH, 0.12 + 0.88 * done, "$g$")
    tile(ax, UX, TY, TW, TH, 0.12 + 0.88 * done, "$u$")

    if phase in ("epilogue", "write"):
        tile(ax, HX, TY, TW, TH, 1.0, "$h$")
        arrow(ax, (GX + TW + 0.3, TY + TH / 2), (HX - 0.3, TY + TH / 2), INK2, 1.0)
        arrow(ax, (UX - 0.3, TY + TH / 2), (HX + TW + 0.3, TY + TH / 2), INK2, 1.0)

    # Memory.
    ax.add_patch(FancyBboxPatch((2, 1.5), 96, 7.5, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=mix(INK3, 0.12), ec=INK3, lw=0.8))
    ax.text(4, 5.25, "Memory", ha="left", va="center", fontsize=8, color=INK2)
    if phase == "write":
        for x, name in ((GX, "$g$"), (HX, "$h$"), (UX, "$u$")):
            arrow(ax, (x + TW / 2, TY - 0.3), (x + TW / 2, 7.9), MEMORY, 1.8)
            ax.add_patch(Rectangle((x, 2.6), TW, 5.3, fc=MATMUL, ec=INK2, lw=0.8))
            ax.text(x + TW / 2, 5.25, name, ha="center", va="center", fontsize=9, color="white")
        ax.text(UX + TW + 2, 5.25, "16 KiB each, bf16", ha="left", va="center", fontsize=7.5, color=INK2)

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

# ---- Figure 4: GIF of one output tile through the fused backward kernel ----------------------
def backward_frame(phase, step=0):
    """`_gated_bwd_kernel`: tiles are 64 x 128 and K = 512 in steps of 64, so 8 steps. K is drawn compressed."""
    n, tw, th, k = 8, 12, 6, 2.6                       # K steps, tile width and height, one K step
    ya, yb, yc = 42, 23.5, 5                           # bottoms of the loop, epilogue and write rows
    m1, m2, r1, r2 = 8, 29, 63, 80                     # tile columns in memory and in registers
    fig = plt.figure(figsize=(W_IN, 4.05))
    ax = fig.add_axes([0.02, 0.0, 0.96, 0.845])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 74.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.03, 0.965, "The backward kernel reads g and u, never dh", fontsize=10.5, fontweight="bold",
             color=INK, va="top")
    fig.text(0.03, 0.905, {
        "start": r"One program computes a 64 × 128 tile of $\mathrm{d}g$ and of $\mathrm{d}u$",
        "loop": rf"K loop, step {step} of {n}: read two slices, add their product to $\mathrm{{d}}h$",
        "load": r"Epilogue: read the matching tiles of $g$ and $u$",
        "compute": r"Epilogue: compute $\mathrm{d}g$ and $\mathrm{d}u$ in registers",
        "write": r"Write $\mathrm{d}g$ and $\mathrm{d}u$. The $\mathrm{d}h$ tile is dropped",
    }[phase], fontsize=8.5, color=INK2, va="top")

    ax.add_patch(FancyBboxPatch((1, 1.5), 45, 71, boxstyle="round,pad=0,rounding_size=1.2", fc=mix(INK3, 0.12),
                                ec=INK3, lw=0.8))
    ax.add_patch(FancyBboxPatch((57, 1.5), 42, 71, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=INK3,
                                lw=0.8, ls=(0, (3, 2))))
    ax.text(3, 71, "Memory", ha="left", va="top", fontsize=8, color=INK2)
    ax.text(59, 71, "Registers of one program", ha="left", va="top", fontsize=8, color=INK2)

    def empty(x, y, name):
        ax.add_patch(Rectangle((x, y), tw, th, fc="white", ec=INK3, lw=0.8, ls=(0, (2, 2))))
        ax.text(x + tw / 2, y + th / 2, name, ha="center", va="center", fontsize=9, color=INK3)

    def transfer(y, text, right):
        arrow(ax, (46.6, y) if right else (56.4, y), (56.4, y) if right else (46.6, y), MEMORY, 1.8)
        ax.text(51.5, y + 1.6, text, ha="center", va="bottom", fontsize=7.5, color=MEMORY)

    # Row 1, the K loop.
    cur = step if phase == "loop" else 0
    strip(ax, 4, ya + n * k / 2 - th / 2, n * k, th, n, True, cur)
    ax.text(4 + n * k / 2, ya + n * k / 2 + th / 2 + 1, r"$\mathrm{d}y$", ha="center", va="bottom", fontsize=9,
            color=INK)
    strip(ax, m2, ya, tw, n * k, n, False, cur)
    ax.text(m2 + tw / 2, ya + n * k + 0.6, r"$W_{\mathrm{down}}^{\top}$", ha="center", va="bottom", fontsize=9,
            color=INK)
    done = 0 if phase == "start" else step / n if phase == "loop" else 1
    yd = ya + n * k / 2 - th / 2
    if phase == "write":
        empty(72, yd, r"$\mathrm{d}h$")
        ax.text(78, yd - 1.2, "never written", ha="center", va="top", fontsize=7.5, color=INK2)
    else:
        tile(ax, 72, yd, tw, th, 0.12 + 0.88 * done, r"$\mathrm{d}h$")
    if phase == "loop":
        transfer(yd + th / 2, "read", True)

    # Row 2, the forward pass's g and u.
    for x, name in ((m1, "$g$"), (m2, "$u$")):
        tile(ax, x, yb, tw, th, 1.0, name)
    ax.text((m1 + m2 + tw) / 2, yb + th + 1, "saved by the forward pass", ha="center", va="bottom", fontsize=7.5,
            color=INK2)
    if phase in ("load", "compute"):
        for x, name in ((r1, "$g$"), (r2, "$u$")):
            tile(ax, x, yb, tw, th, 1.0, name)
    if phase == "load":
        transfer(yb + th / 2, "read", True)

    # Row 3, the results.
    for x, name in ((m1, r"$\mathrm{d}g$"), (m2, r"$\mathrm{d}u$")):
        tile(ax, x, yc, tw, th, 1.0, name) if phase == "write" else empty(x, yc, name)
    if phase in ("compute", "write"):
        for x, name in ((r1, r"$\mathrm{d}g$"), (r2, r"$\mathrm{d}u$")):
            tile(ax, x, yc, tw, th, 1.0, name)
    if phase == "compute":
        ax.text(78, 20.2, r"$\mathrm{d}g = \mathrm{d}h \odot u \odot \mathrm{silu}'(g)$", ha="center", va="center",
                fontsize=8, color=INK)
        ax.text(78, 15.2, r"$\mathrm{d}u = \mathrm{d}h \odot \mathrm{silu}(g)$", ha="center", va="center",
                fontsize=8, color=INK)
    if phase == "write":
        transfer(yc + th / 2, "write", False)
    return grab(fig)


bwd = ([backward_frame("start")] + [backward_frame("loop", k) for k in range(1, 9)]
       + [backward_frame(p) for p in ("load", "compute", "write")])
save_gif(bwd, [2200] + [500] * 7 + [900, 2200, 2600, 3000], "p3-epilogue-bwd")


# ---- Figure 5: each read and write of a 224 MiB tensor per MLP layer (calculated) ------------
T = 65536 * 1792 * 2 / 2**20      # MiB per (65,536 x 1,792) bf16 tensor = 224
assert T == 224


def bytes_figure():
    g, u, h, dh, dg, du = "$g$", "$u$", "$h$", r"$\mathrm{d}h$", r"$\mathrm{d}g$", r"$\mathrm{d}u$"
    fwd = [("write", g), ("write", u), ("read", g), ("read", u), ("write", h)]
    bwd = [("write", dh), ("read", dh), ("read", g), ("read", u), ("write", dg), ("write", du)]
    groups = [  # (pass, transfers with separate kernels, indices the fused kernel keeps)
        ("Forward, training", fwd, {0, 1, 4}),
        ("Forward, evaluation", fwd, {4}),
        ("Backward", bwd, {2, 3, 4, 5}),
    ]
    fig = plt.figure(figsize=(W_IN, 3.9))
    ax = fig.add_axes([0.02, 0.01, 0.96, 0.9])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 71)
    ax.axis("off")
    fig.text(0.03, 0.97, "Fusing the gate removes these reads and writes", fontsize=10.5, fontweight="bold",
             color=INK, va="top")
    x0, w, bh = 17, 11.6, 7.2
    ly = 67
    for x, fc, ls, text in ((2, mix(MEMORY, 0.25), "-", "Read"), (17, MEMORY, "-", "Write"),
                            (33, "white", (0, (2, 2)), "Removed by fusing")):
        ax.add_patch(Rectangle((x, ly), 3.4, 3.4, fc=fc, ec=INK3 if fc == "white" else MEMORY, lw=0.8, ls=ls))
        ax.text(x + 4.8, ly + 1.7, text, ha="left", va="center", fontsize=8, color=INK2)
    ax.text(98, ly + 1.7, "1 block = 224 MiB", ha="right", va="center", fontsize=8, color=INK2)
    top = 63
    for name, ops, keep in groups:
        ax.text(2, top, name, ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK)
        for row, kept in enumerate((set(range(len(ops))), keep)):
            y = top - 11 - row * (bh + 0.9)
            ax.text(x0 - 1.5, y + bh / 2, ("Separate", "Fused")[row], ha="right", va="center", fontsize=8, color=INK2)
            for i, (op, t) in enumerate(ops):
                on, write = i in kept, op == "write"
                ax.add_patch(Rectangle((x0 + i * w + 0.3, y), w - 0.6, bh,
                                       fc="white" if not on else MEMORY if write else mix(MEMORY, 0.25),
                                       ec=MEMORY if on else INK3, lw=0.8, ls="-" if on else (0, (2, 2))))
                if on:
                    ax.text(x0 + (i + 0.5) * w, y + bh / 2, f"{op} {t}", ha="center", va="center", fontsize=8,
                            color="white" if write else INK)
            ax.text(98, y + bh / 2, f"{len(kept) * T:,.0f}", ha="right", va="center", fontsize=8.5, color=INK,
                    fontweight="bold")
        top -= 21.3
    ax.text(98, 63, "MiB", ha="right", va="top", fontsize=8, color=INK2)
    save(fig, "p3-bytes")
    plt.close(fig)


bytes_figure()


# ---- Figure 6: the gate fusion's result (measured, and a projection) -------------------------
def result_figure():
    """Step and evaluation: job 155 (results/adopt_gated_mlp.md). Full run: README rows 7 and 8,
    calculated from 9,375 steps and 100 evaluations."""
    panels = [
        ("Training step", "ms", 458.45, 417.38, "{:.0f}"),
        ("Evaluation pass", "s", 2.6242, 2.0513, "{:.2f}"),
        ("Projected full run", "min", 74.52, 66.85, "{:.2f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 2.7), layout="none")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.76, bottom=0.12, wspace=0.18)
    for ax, (name, unit, a, b, fmt) in zip(axes, panels):
        ax.bar([0, 1], [a, b], width=0.72, color=[BEFORE, AFTER])
        for x, v in enumerate((a, b)):
            ax.annotate(f"{fmt.format(v)} {unit}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8.5, color=INK2)
        ax.text(1, b / 2, f"−{(1 - b / a) * 100:.0f}%", ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="white")
        ax.set_title(name, fontsize=9, color=INK, pad=6)
        ax.set_xticks([0, 1], ["Separate", "Fused"])
        ax.tick_params(axis="x", length=0)
        ax.set_yticks([])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, a * 1.15)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
    fig.text(0.5, 0.97, "The fused gate speeds up training and evaluation", fontsize=10.5, fontweight="bold",
             color=INK, ha="center", va="top")
    save(fig, "p3-result")
    plt.close(fig)


result_figure()


# ---- Figures 7, 8 and 9: kernels before and after each change, drawn to time ----------------
def diagram(name, title, height, draw):
    """Blank canvas, 100 units wide, with a title above it. draw(ax) fills it."""
    fig = plt.figure(figsize=(W_IN, W_IN * height / 100 + 0.35))
    ax = fig.add_axes([0, 0, 1, W_IN * height / 100 / (W_IN * height / 100 + 0.35)])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.text(0.5, 0.985, title, fontsize=10.5, fontweight="bold", color=INK, ha="center", va="top")
    draw(ax)
    save(fig, name)
    plt.close(fig)


def kernel(ax, xc, y, w, t, ms_h, text, colour, fs=8, sep="\n"):
    """One kernel, its height proportional to its time. Returns the y of its top edge."""
    h = t * ms_h
    ax.add_patch(FancyBboxPatch((xc - w / 2, y), w, h, boxstyle="round,pad=0,rounding_size=1",
                                fc=mix(colour, 0.25), ec=INK, lw=1.1))
    ax.text(xc, y + h / 2, f"{text}{sep}{t:.2f} ms", ha="center", va="center", fontsize=fs, color=INK,
            linespacing=1.3)
    return y + h


def note(ax, x, y, text, ha="left", fs=7.5, color=INK2, **kw):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, linespacing=1.25, **kw)


def gate_diagram():
    """Before: job 96 (results/compiled_kernels). After: job 155, split weight gradient
    (results/adopt_gated_mlp.md). ms per call."""
    mm, silu = 32.10 / 16, 23.352 / 8
    dh, gate_b = 2.02, 4.88
    fwd, bwd = 36.837 / 8, 37.290 / 8
    s, w, gap, y0 = 7.5, 22, 8, 9
    print(f"gate per layer: forward {2 * mm + silu:.2f} -> {fwd:.2f}, backward {dh + gate_b:.2f} -> {bwd:.2f}")

    def draw(ax):
        def ends(x, top, total, below, above):
            arrow(ax, (x, y0 - 5), (x, y0 - 0.2), INK)
            note(ax, x, y0 - 6.8, below, "center")
            arrow(ax, (x, top), (x, top + 5), INK)
            note(ax, x, top + 6.8, above, "center")
            note(ax, x, top + 11, f"{total:.2f} ms", "center", 9.5, INK, fontweight="bold")

        x = 13
        y = kernel(ax, x, y0, w, mm, s, r"$x\,W_{\mathrm{gate}}$", MATMUL)
        y = kernel(ax, x, y, w, mm, s, r"$x\,W_{\mathrm{up}}$", MATMUL)
        arrow(ax, (x, y), (x, y + gap - 0.2), INK)
        note(ax, x + 1.5, y + gap / 2, "$g$, $u$")
        y = kernel(ax, x, y + gap, w, silu, s, r"$\mathrm{silu}(g) \odot u$", MEMORY)
        ends(x, y, 2 * mm + silu, "$x$", "$h$")
        x = 37
        y = kernel(ax, x, y0, w, fwd, s, "Both multiplies\nand the gate", AFTER)
        ends(x, y, fwd, "$x$", "$g$, $u$, $h$")
        x = 63
        y = kernel(ax, x, y0, w, dh, s, r"$\mathrm{d}y\,W_{\mathrm{down}}^{\top}$", MATMUL)
        arrow(ax, (x, y), (x, y + gap - 0.2), INK)
        note(ax, x + 1.5, y + gap / 2, r"$\mathrm{d}h$")
        y = kernel(ax, x, y + gap, w, gate_b, s, "Gate\nbackward", MEMORY)
        ends(x, y, dh + gate_b, r"$\mathrm{d}y$", r"$\mathrm{d}g$, $\mathrm{d}u$")
        x = 87
        y = kernel(ax, x, y0, w, bwd, s, "Multiply and\ngate backward", AFTER)
        ends(x, y, bwd, r"$\mathrm{d}y$", r"$\mathrm{d}g$, $\mathrm{d}u$")
        ax.plot([50, 50], [3, H - 8], color=INK3, lw=0.8, ls=(0, (3, 2)))
        for x, t in ((25, "Forward"), (75, "Backward")):
            note(ax, x, H - 2, t, "center", 9.5, INK, fontweight="bold")
        for x, t in ((13, "Separate"), (37, "Fused"), (63, "Separate"), (87, "Fused")):
            note(ax, x, H - 6.5, t, "center", 8.5)

    H = y0 + (2 * mm + silu) * s + gap + 22
    diagram("p3-gate-kernels", "Fusing the gate saves over 2 ms per pass", H, draw)


def residual_diagram():
    """Before: job 352. After: job 389 (results/hill/profile*.json, forward tables)."""
    down, norm, fused = 11.8583 / 8, 12.5838 / 7, 20.6446 / 7
    s, w, gap, y0 = 14, 34, 9, 9
    H = y0 + (down + norm) * s + gap + 20
    print(f"residual per boundary: {down + norm:.2f} -> {fused:.2f}")

    def draw(ax):
        def outputs(x, top, total):
            for dx, t, ha in ((-9, "new residual\n128 MiB", "right"), (9, "normalized\n64 MiB", "left")):
                arrow(ax, (x + dx, top), (x + dx, top + 7), INK)
                note(ax, x + dx + (1.5 if dx > 0 else -1.5), top + 4, t, ha)
            note(ax, x, top + 11, f"{total:.2f} ms", "center", 9.5, INK, fontweight="bold")

        x = 25
        arrow(ax, (x, y0 - 6), (x, y0 - 0.2), INK)
        note(ax, x + 1.5, y0 - 4, "$h$, 224 MiB")
        y = kernel(ax, x, y0, w, down, s, r"$h\,W_{\mathrm{down}}$", MATMUL, 8.5)
        arrow(ax, (x + 7, y), (x + 7, y + gap - 0.2), INK)
        note(ax, x + 8.5, y + gap / 2, "$y$, 64 MiB")
        arrow(ax, (x - 7, y + 2.5), (x - 7, y + gap - 0.2), INK)
        note(ax, x - 8.5, y + gap / 2, "residual\n128 MiB", "right")
        y = kernel(ax, x, y + gap, w, norm, s, "Residual add\nand RMSNorm", MEMORY, 8.5)
        outputs(x, y, down + norm)
        x = 75
        for dx, t, ha in ((-7, "residual\n128 MiB", "right"), (7, "$h$, 224 MiB", "left")):
            arrow(ax, (x + dx, y0 - 6), (x + dx, y0 - 0.2), INK)
            note(ax, x + dx + (1.5 if dx > 0 else -1.5), y0 - 4, t, ha)
        y = kernel(ax, x, y0, w, fused, s, "$h\\,W_{\\mathrm{down}}$,\nresidual add\nand RMSNorm", AFTER, 8.5)
        outputs(x, y, fused)
        for x, t in ((25, "Separate"), (75, "Fused")):
            note(ax, x, H - 2.5, t, "center", 9.5, INK)

    diagram("p3-residual-kernels", "The add and the norm join the down projection", H, draw)


def qkv_diagram():
    """One layer's backward pass. Before: job 145. After: job 149 (results/merged_qkv.md)."""
    rot, dx1, dw1, norm = 16.16 / 8, 15.17 / 24, 16.11 / 24, 19.14 / 7
    rot2, dx2, dw2, norm2 = 20.47 / 8, 1.60, 9.75 / 8, 14.87 / 7
    s, w, gap, y0 = 10, 45, 8, 8
    before, after = rot + 3 * dx1 + 3 * dw1 + norm, rot2 + dx2 + dw2 + norm2
    H = y0 + before * s + 2 * gap + 18
    print(f"qkv backward per layer: {before:.2f} -> {after:.2f}")

    def draw(ax):
        def finish(x, top, total):
            arrow(ax, (x, top), (x, top + 5), INK)
            note(ax, x, top + 9, f"{total:.2f} ms", "center", 9.5, INK, fontweight="bold")

        x = 25
        arrow(ax, (x, y0 - 5), (x, y0 - 0.2), INK)
        y = kernel(ax, x, y0, w, rot, s, "Rotary backward", MEMORY)
        arrow(ax, (x, y), (x, y + gap - 0.2), INK)
        note(ax, x + 1.2, y + gap / 2, r"$\mathrm{d}q$, $\mathrm{d}k$, $\mathrm{d}v$")
        y += gap
        for c in "qkv":
            y = kernel(ax, x, y, w, dw1, s, rf"$\mathrm{{d}}W_{c}$", MATMUL, sep="   ")
        for c in "qkv":
            y = kernel(ax, x, y, w, dx1, s, rf"$\mathrm{{d}}{c}\,W_{c}^{{\top}}$", MATMUL, sep="   ")
        arrow(ax, (x, y), (x, y + gap - 0.2), INK)
        note(ax, x + 1.2, y + gap / 2, "3 parts of $\\mathrm{d}x$")
        y = kernel(ax, x, y + gap, w, norm, s, "Add the 3 parts,\nRMSNorm backward", MEMORY)
        finish(x, y, before)
        x = 75
        arrow(ax, (x, y0 - 5), (x, y0 - 0.2), INK)
        y = kernel(ax, x, y0, w, rot2, s, "Rotary backward,\nplus copying $\\mathrm{d}v$", MEMORY)
        arrow(ax, (x, y), (x, y + gap - 0.2), INK)
        note(ax, x + 1.2, y + gap / 2, r"$\mathrm{d}q$, $\mathrm{d}k$, $\mathrm{d}v$ in one buffer")
        y = kernel(ax, x, y + gap, w, dw2, s, r"$\mathrm{d}W_{qkv}$", MATMUL)
        y = kernel(ax, x, y, w, dx2, s,
                   r"$\mathrm{d}q\,W_q^{\top} + \mathrm{d}k\,W_k^{\top} + \mathrm{d}v\,W_v^{\top}$", MATMUL)
        arrow(ax, (x, y), (x, y + gap - 0.2), INK)
        note(ax, x + 1.2, y + gap / 2, r"$\mathrm{d}x$")
        y = kernel(ax, x, y + gap, w, norm2, s, "RMSNorm backward", MEMORY)
        finish(x, y, after)
        for x, t in ((25, "Three weights"), (75, "One merged weight")):
            note(ax, x, H - 2.5, t, "center", 9.5, INK)

    diagram("p3-qkv-kernels", "Six backward multiplies become two", H, draw)


gate_diagram()
residual_diagram()
qkv_diagram()


# ---- Figure 10: step time saved by the three changes in this post (measured) -----------------
def three_fusions():
    """Paired step-time savings in ms. Gate: job 155 (adopt_gated_mlp.md), one pair.
    Merged QKV: job 163 (adopt_merged_qkv.md), two pairs. Residual and RMSNorm in the down
    projection: jobs 387 and 388 (hill/README.md), one pair per seed."""
    rows = [  # (label, per-pair savings in ms)
        ("SiLU gate in\nthe MLP", [458.45 - 417.38]),
        ("Residual add\nand RMSNorm", [307.53 - 303.84, 307.11 - 305.05]),
        ("Merged query,\nkey and value\n(K loop)", [410.03 - 399.97, 410.75 - 400.22]),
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


three_fusions()

print("ok", (OUT / "p3-epilogue.gif").stat().st_size)
