"""Poster figures and markdown tables from the E3/E4/E5 result files.

Reads ``results/poster/e3/e3_runs.csv`` (+ ``results/poster/e4/*/e3_runs.csv``) and
``results/poster/e5/e5_grid.csv`` and writes:

* ``e3_heads.png``: A_avg (mean +- std over 3 seeds) of each head per dataset;
* ``e4_backbone_vs_head.png``: spread across backbones vs spread across heads;
* ``e5_heatmap_<dataset>.png``: mean A_avg over gamma x D, test-picked and val-picked cells;
* ``tables.md``: the same numbers as markdown tables.

Usage:
    python scripts/poster/make_figures.py --results results/poster
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DATASETS = ('cifar100', 'dtd', 'aircraft')
NAMES = {'cifar100': 'CIFAR-100', 'dtd': 'DTD', 'aircraft': 'FGVC-Aircraft'}
HEADS = ('foal', 'ncm', 'slda', 'ranpac')
HEAD_NAMES = {'foal': 'F-OAL', 'ncm': 'NCM', 'slda': 'SLDA', 'ranpac': 'RanPAC'}


def read(path: Path) -> list[dict]:
    """Read a csv file into dicts (empty list if missing)."""
    return list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else []


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation."""
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def e3_figure(rows: list[dict], out: Path, md: list[str]) -> None:
    """Grouped bars: head x dataset, plus a markdown table with paired gaps to F-OAL."""
    by = defaultdict(list)
    for r in rows:
        by[(r['dataset'], r['head'])].append(float(r['a_avg']))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.2
    for k, h in enumerate(HEADS):
        ms = [mean_std(by[(d, h)]) if by[(d, h)] else (np.nan, 0) for d in DATASETS]
        ax.bar(np.arange(3) + (k - 1.5) * width, [m for m, _ in ms], width, yerr=[s for _, s in ms],
               label=HEAD_NAMES[h], capsize=2)
    ax.set_xticks(range(3), [NAMES[d] for d in DATASETS])
    ax.set_ylabel('A_avg (%)')
    ax.set_ylim(40, 100)
    ax.legend(ncol=4, fontsize=8)
    ax.set_title('Same frozen ViT features, different classifier (3 seeds)')
    fig.tight_layout()
    fig.savefig(out / 'e3_heads.png', dpi=200)
    md += ['## E3: classifier swap on the same features (A_avg %, mean ± std, 3 seeds)', '',
           '| Dataset | ' + ' | '.join(HEAD_NAMES[h] for h in HEADS) + ' |', '|---' * 5 + '|']
    for d in DATASETS:
        cells = []
        for h in HEADS:
            cells.append('{:.2f} ± {:.2f}'.format(*mean_std(by[(d, h)])) if by[(d, h)] else '–')
        md.append(f'| {NAMES[d]} | ' + ' | '.join(cells) + ' |')
    md.append('')


def e4_figure(rows: list[dict], out: Path, md: list[str]) -> None:
    """Range of mean A_avg across backbones (per head) vs across heads (per backbone)."""
    by = defaultdict(list)
    for r in rows:
        by[(r['dataset'], r.get('backbone') or 'augreg2_in21k_ft_in1k', r['head'])].append(float(r['a_avg']))
    backbones = sorted({r.get('backbone') or 'augreg2_in21k_ft_in1k' for r in rows})
    if len(backbones) < 2:
        return
    md += ['## E4: backbone x head (A_avg %, mean of 3 seeds)', '']
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, d in zip(axes, DATASETS):
        for h in HEADS:
            ys = [statistics.mean(by[(d, b, h)]) if by[(d, b, h)] else np.nan for b in backbones]
            ax.plot(range(len(backbones)), ys, marker='o', label=HEAD_NAMES[h])
        ax.set_xticks(range(len(backbones)), backbones, rotation=20, fontsize=7)
        ax.set_title(NAMES[d])
        md += [f'**{NAMES[d]}**', '', '| Backbone | ' + ' | '.join(HEAD_NAMES[h] for h in HEADS) + ' |',
               '|---' * 5 + '|']
        for b in backbones:
            md.append(f'| {b} | ' + ' | '.join(f'{statistics.mean(by[(d, b, h)]):.2f}' if by[(d, b, h)] else '–'
                                              for h in HEADS) + ' |')
        md.append('')
    axes[0].set_ylabel('A_avg (%)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'e4_backbone_vs_head.png', dpi=200)


def e5_figures(rows: list[dict], summary: dict, out: Path, md: list[str]) -> None:
    """Heatmap of mean A_avg over gamma x D per dataset; table of the selection rules."""
    grid = [r for r in rows if r['gamma'] != 'gcv']
    gammas = sorted({float(r['gamma']) for r in grid})
    dims = sorted({int(r['dim']) for r in grid})
    md += ['## E5/E9: picking gamma and D (A_avg %, 3 seeds)', '',
           '| Dataset | Default γ=1, D=1000 | Picked on test (paper) | Picked on train-val (online) | '
           'Optimism | GCV γ, D=1000 |', '|---' * 6 + '|']
    for d in DATASETS:
        cells = defaultdict(list)
        for r in grid:
            if r['dataset'] == d:
                cells[(float(r['gamma']), int(r['dim']))].append(float(r['a_avg']))
        if not cells:
            continue
        mat = np.array([[statistics.mean(cells[(g, D)]) if cells[(g, D)] else np.nan for D in dims] for g in gammas])
        fig, ax = plt.subplots(figsize=(5, 3.6))
        im = ax.imshow(mat, aspect='auto', cmap='viridis', origin='lower')
        ax.set_xticks(range(len(dims)), dims)
        ax.set_yticks(range(len(gammas)), [f'{g:g}' for g in gammas])
        ax.set_xlabel('D (projection size)')
        ax.set_ylabel('gamma')
        for i in range(len(gammas)):
            for j in range(len(dims)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f'{mat[i, j]:.1f}', ha='center', va='center', fontsize=6, color='w')
        fig.colorbar(im, ax=ax, label='A_avg (%)')
        ax.set_title(f'{NAMES[d]}: mean A_avg over gamma x D')
        fig.tight_layout()
        fig.savefig(out / f'e5_heatmap_{d}.png', dpi=200)
        s = summary.get(d)
        if s:
            ps = s['per_seed']
            f = lambda key: '{:.2f} ± {:.2f}'.format(*mean_std([p[key] if not isinstance(p[key], dict) else p[key]['a_avg'] for p in ps]))  # noqa: E731
            gcv = [p['gcv_d1000'] for p in ps if p['gcv_d1000'] is not None]
            md.append(f'| {NAMES[d]} | {f("default")} | {f("test_pick")} | {f("val_pick")} | '
                      f'{s["optimism_mean"]:.2f} ± {s["optimism_std"]:.2f} | '
                      + ('{:.2f} ± {:.2f}'.format(*mean_std(gcv)) if gcv else '–') + ' |')
    md.append('')


def main() -> None:
    """Build every available figure and ``tables.md`` under the results directory."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default='results/poster')
    args = parser.parse_args()
    root = Path(args.results)
    out = root / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    md: list[str] = ['# Poster result tables', '']
    e3 = read(root / 'e3' / 'e3_runs.csv')
    if e3:
        e3_figure(e3, out, md)
    e4 = list(e3)
    for p in sorted((root / 'e4').glob('*/e3_runs.csv')):
        e4 += read(p)
    if e4:
        e4_figure(e4, out, md)
    e5 = read(root / 'e5' / 'e5_grid.csv')
    if e5:
        summary_path = root / 'e5' / 'e5_summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
        e5_figures(e5, summary, out, md)
    (out / 'tables.md').write_text('\n'.join(md), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
