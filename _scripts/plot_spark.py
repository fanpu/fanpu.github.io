"""Render the Spark posts with mlstyle and matplotlib.

Run with PYTHONPATH=~/.claude/plotting-style python3 _scripts/plot_spark.py
Pass a path to spark-llm-kernels if it isn't a sibling of this website.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from mlstyle import figsize, mpl as ms, tokens as T

SITE = Path(__file__).resolve().parents[1]
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else SITE.parent / 'spark-llm-kernels'
OUT = SITE / 'assets/img/posts/spark'
BLUE, ORANGE = T.PALETTE[:2]


def records(file, kind, job):
    with (REPO / 'results' / file).open() as f:
        return [row for row in map(json.loads, f)
                if row.get('kind') == kind and row.get('pasar_job') == job]


def save(fig, name):
    ms.save(fig, OUT / name)
    # Jekyll excludes the original PNG files. Keep labels crisp on the web.
    fig.savefig(OUT / f'{name}.webp', pil_kwargs={'lossless': True})
    plt.close(fig)


def profile():
    section = (REPO / 'RESULTS.md').read_text().split('### Where the time goes')[1]
    rows = [line.split('|') for line in section.split('\n\n')[2].splitlines()[2:]]
    totals = {row[1].strip(): float(row[5]) for row in rows}
    def total(prefix):
        value, = [v for k, v in totals.items() if k.startswith(prefix)]
        return value

    parts = {
        'Matrix multiplies': total('Matmuls'),
        'Residual RMSNorm': total('Residual-stream'),
        'Rotary + Q/K norm': total('Rotary') + total('q/k norm backward') + total('q/k norm scale'),
        'Attention': total('Attention'),
        'SiLU gate': total('SiLU'),
        'Loss': total('Loss'),
    }
    parts['Other'] = totals['Total'] - sum(parts.values())
    fig, ax = plt.subplots(figsize=figsize(aspect=.70))
    for y, (name, v) in enumerate(parts.items()):
        ax.barh(y, v, height=.59, color=BLUE if name.startswith('Rotary') else T.INK3)
        ax.text(v + 4, y, f'{v:.1f}', va='center')
    ax.set_yticks(range(len(parts)), list(parts))
    ax.set(xlim=(0, 235), ylim=(len(parts)-.35, -.65), xlabel='GPU time per training step (ms)')
    ms.titles(ax, 'Where did the GPU spend its time?', 'Compiled PyTorch  ·  mean of 3 steps')
    save(fig, 'step-profile')


def phases(name, title, labels, forward, backward, limits, ticks):
    fig, ax = plt.subplots(figsize=figsize(aspect=.66))
    for label, values, color in [('Forward', forward, BLUE), ('Backward', backward, ORANGE)]:
        xs = range(len(values))
        ax.plot(xs, values, marker='o', color=color)
        ax.annotate(label, (xs[-1], values[-1]), xytext=(8, 0), textcoords='offset points',
                    va='center', fontweight='medium')
        for i, v in enumerate(values):
            above = label == 'Backward'
            ax.annotate(f'{v:.2f}', (i, v), xytext=(-7 if len(values) == 2 and i == 0 and not above else 0, 6 if above else -6),
                        textcoords='offset points', ha='center', va='bottom' if above else 'top')
    ax.set_xticks(range(len(labels)), labels)
    ax.set(xlim=(-.15*len(labels), len(labels)-1+.32*len(labels)), ylim=limits,
           yticks=ticks, ylabel='Kernel time per step (ms)')
    ms.titles(ax, title, 'Compiled training  ·  8 calls per pass')
    save(fig, name)


def rotary():
    runs = {r['dump']: r for r in records('rotary_v2.jsonl', 'compiled_step_dump', 160)}
    def series(phase):
        return [runs[key][f'rotary_{phase}_ms_per_step'] for key in ('base', 'base-epsfix', 'final')]
    phases('rotary-precision', 'Casting epsilon sped up the forward pass',
           ['Fused', 'FP32 epsilon', '+ shared table\nand fixed launch'],
           series('fwd'), series('bwd'), (8, 18), range(8, 19, 2))


def tiles():
    with (REPO / 'results/gated_v2.jsonl').open() as f:
        run, = [r for r in map(json.loads, f) if r.get('pasar_job') == 169
                and r.get('label') == 'p-dev-recompute-bitwise-and-isolated-times']
    def timing(pattern):
        value, = re.findall('^bwd ' + pattern + r' ([\d.]+)', run['text'], re.M)
        return float(value)

    fig, ax = plt.subplots(figsize=figsize(aspect=.68))
    baseline = timing(r'load \(pinned\)')
    ax.axhline(baseline, color=T.INK3, ls='--', lw=1.1)
    ax.text(1.08, baseline+.045, f'Load {baseline:.2f}', va='bottom', color=T.INK2)
    measurements = {'load': baseline}
    for m, n, color in [(64, 128, T.PALETTE[2]), (128, 64, T.PALETTE[3])]:
        values = [timing(f'recompute BM={m} BN={n} BK={k} warps=4 stages={s}:')
                  for k, s in [(64, 3), (32, 4)]]
        measurements[f"{m}x{n}"] = values
        ax.plot([0, 1], values, color=color, marker='o')
        ax.text(1.08, values[-1], f'{m} × {n} tile', va='center', fontweight='medium')
        for i, v in enumerate(values):
            ax.annotate(f'{v:.2f}', (i, v), xytext=(0, 6 if m == 64 else -6),
                        textcoords='offset points', ha='center', va='bottom' if m == 64 else 'top')
    ax.set_xticks([0, 1], ['64 terms\n3 stages', '32 terms\n4 stages'])
    ax.set(xlim=(-.32, 1.64), ylim=(4.5, 6.5), yticks=[4.5, 5, 5.5, 6, 6.5], ylabel='Backward time per call (ms)')
    ms.titles(ax, 'The same tuning change had opposite effects',
              'Isolated backward kernel  ·  4 warps per program')
    save(fig, 'mlp-tiles')
    (SITE / '_data/spark_tiles.json').write_text(json.dumps(measurements, indent=2) + '\n')


def gated():
    runs = {r['label']: r for r in records('gated_v2.jsonl', 'dump-summary', 171)}
    def series(phase):
        values = []
        for key in ('p-control-o', 'p-final'):
            row, = [k for k in runs[key]['kernels'] if k['kernel'] == f'_gated_{phase}_kernel']
            assert row['calls_per_step'] == 8
            values.append(row['ms_per_step'])
        return values
    phases('mlp-recompute', 'The forward pass got 14 ms faster',
           ['Save', 'Recompute'], series('fwd'), series('bwd'), (19, 41), range(20, 41, 5))


if __name__ == '__main__':
    ms.use('blog')
    OUT.mkdir(parents=True, exist_ok=True)
    profile()
    rotary()
    tiles()
    gated()
