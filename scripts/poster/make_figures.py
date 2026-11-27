"""Poster figures and markdown tables from the P2/P3/P6 result files.

Reads ``results/poster/p2_head_swap/runs.csv`` (+ ``results/poster/p3_backbone_swap/*/runs.csv``) and
``results/poster/p6_gamma_dim_selection/grid.csv`` and writes:

* ``p2_head_swap.png``: A_avg (mean +- std over 3 seeds) of each head per dataset;
* ``p3_backbone_vs_head.png``: spread across backbones vs spread across heads;
* ``p6_heatmap_<dataset>.png``: mean A_avg over gamma x D, test-picked and val-picked cells;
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


def p2_figure(rows: list[dict], out: Path, md: list[str]) -> None:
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
    fig.savefig(out / 'p2_head_swap.png', dpi=200)
    md += ['## P2: classifier swap on the same features (A_avg %, mean ± std, 3 seeds)', '',
           '| Dataset | ' + ' | '.join(HEAD_NAMES[h] for h in HEADS) + ' |', '|---' * 5 + '|']
    for d in DATASETS:
        cells = []
        for h in HEADS:
            cells.append('{:.2f} ± {:.2f}'.format(*mean_std(by[(d, h)])) if by[(d, h)] else '–')
        md.append(f'| {NAMES[d]} | ' + ' | '.join(cells) + ' |')
    md.append('')


def p3_figure(rows: list[dict], out: Path, md: list[str]) -> None:
    """Range of mean A_avg across backbones (per head) vs across heads (per backbone)."""
    by = defaultdict(list)
    for r in rows:
        by[(r['dataset'], r.get('backbone') or 'augreg2_in21k_ft_in1k', r['head'])].append(float(r['a_avg']))
    backbones = sorted({r.get('backbone') or 'augreg2_in21k_ft_in1k' for r in rows})
    if len(backbones) < 2:
        return
    md += ['## P3: backbone x head (A_avg %, mean of 3 seeds)', '']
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
    fig.savefig(out / 'p3_backbone_vs_head.png', dpi=200)


def p6_figures(rows: list[dict], summary: dict, out: Path, md: list[str]) -> None:
    """Heatmap of mean A_avg over gamma x D per dataset; table of the selection rules."""
    grid = [r for r in rows if r['gamma'] != 'gcv']
    gammas = sorted({float(r['gamma']) for r in grid})
    dims = sorted({int(r['dim']) for r in grid})
    md += ['## P6: picking gamma and D (A_avg %, 3 seeds)', '',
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
        fig.savefig(out / f'p6_heatmap_{d}.png', dpi=200)
        s = summary.get(d)
        if s:
            ps = s['per_seed']
            f = lambda key: '{:.2f} ± {:.2f}'.format(*mean_std([p[key] if not isinstance(p[key], dict) else p[key]['a_avg'] for p in ps]))  # noqa: E731
            gcv = [p['gcv_d1000'] for p in ps if p['gcv_d1000'] is not None]
            md.append(f'| {NAMES[d]} | {f("default")} | {f("test_pick")} | {f("val_pick")} | '
                      f'{s["optimism_mean"]:.2f} ± {s["optimism_std"]:.2f} | '
                      + ('{:.2f} ± {:.2f}'.format(*mean_std(gcv)) if gcv else '–') + ' |')
    md.append('')


def p7_figure(rows: list[dict], out: Path, md: list[str]) -> None:
    """A_avg vs gamma, float32 vs float64, official RLS update (L2)."""
    rows = [r for r in rows if r['batch_size'] == '10']
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    md += ['## P7: float32 vs float64 RLS (official update; A_avg %)', '',
           '| Dataset | D | gamma | float64 | float32 | float32, symmetrized R |', '|---' * 6 + '|']
    for ax, d in zip(axes, ('cifar100', 'aircraft')):
        for dim, ls in (('1000', '-'), ('5000', ':')):
            for dt, color in (('float64', 'tab:blue'), ('float32', 'tab:red')):
                pts = defaultdict(list)
                for r in rows:
                    if r['dataset'] == d and r['dim'] == dim and r['dtype'] == dt and r['form'] == 'official':
                        pts[float(r['gamma'])].append(float(r['a_avg']))
                if pts:
                    g = sorted(pts)
                    ax.plot(g, [statistics.mean(pts[x]) for x in g], ls, marker='o', color=color,
                            label=f'{dt}, D={dim}')
        ax.set_xscale('log')
        ax.set_xlabel('gamma')
        ax.set_title(NAMES[d])
        ax.legend(fontsize=7)
    axes[0].set_ylabel('A_avg (%)')
    fig.tight_layout()
    fig.savefig(out / 'p7_float32_precision.png', dpi=200)
    cell = defaultdict(list)
    for r in rows:
        cell[(r['dataset'], r['dim'], float(r['gamma']), r['dtype'], r['form'])].append(float(r['a_avg']))
    for d, dim, g in sorted({(k[0], k[1], k[2]) for k in cell}, key=lambda k: (k[0], int(k[1]), -k[2])):
        def f(dt: str, form: str) -> str:
            vals = cell[(d, dim, g, dt, form)]
            return f'{statistics.mean(vals):.2f}' if vals else '–'
        md.append(f'| {NAMES[d]} | {dim} | {g:g} | {f("float64", "official")} | {f("float32", "official")} | '
                  f'{f("float32", "symmetric")} |')
    md.append('')


def p4_figure(summary: dict, out: Path, md: list[str]) -> None:
    """A_avg and rare-class accuracy vs imbalance ratio (intra-task long tail, W2)."""
    heads = ('foal', 'foal_air', 'slda', 'ncm', 'ranpac')
    labels = {**HEAD_NAMES, 'foal_air': 'F-OAL + AIR weights'}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    md += ['## P4: long-tailed streams (intra-task; A_avg % / rare-third accuracy %)', '']
    for ax, d in zip(axes, ('cifar100', 'aircraft')):
        if d not in summary:
            continue
        table = summary[d]['intra']
        md += [f'**{NAMES[d]}**', '', '| Head | ' + ' | '.join(f'rho={r}' for r in (1, 10, 50, 100)) + ' |',
               '|---' * 5 + '|']
        for h in heads:
            rhos = [r for r in (1, 10, 50, 100) if f'{h}/rho{r}' in table]
            ax.plot(rhos, [table[f'{h}/rho{r}']['few'] for r in rhos], marker='o', label=labels[h])
            md.append(f'| {labels[h]} | ' + ' | '.join(
                f"{table[f'{h}/rho{r}']['a_avg']:.2f} / {table[f'{h}/rho{r}']['few']:.1f}"
                if f'{h}/rho{r}' in table else '–' for r in (1, 10, 50, 100)) + ' |')
        md.append('')
        ax.set_xscale('log')
        ax.set_xlabel('imbalance ratio rho')
        ax.set_title(NAMES[d])
    axes[0].set_ylabel('accuracy on rare classes (%)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'p4_class_imbalance.png', dpi=200)


def p5_figure(summary: dict, out: Path, md: list[str]) -> None:
    """Final accuracy on the last domain vs on all domains per head (L3)."""
    per = summary['per_head']
    md += ['## P5: drifting DTD domains clean→blur→noise→gray→lowres (%, mean of 3 seeds)', '',
           '| Head | Current domain (mean over stages) | Last domain, end | All domains, end | '
           'Seen domains (mean over stages) |', '|---' * 5 + '|']
    for h, m in per.items():
        md.append(f"| {h} | {m['current_domain_mean']:.2f} | {m['final_last_domain']:.2f} | "
                  f"{m['final_all_domains']:.2f} | {m['seen_domains_avg']:.2f} |")
    md.append('')
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for h, m in per.items():
        ax.scatter(m['final_all_domains'], m['final_last_domain'])
        ax.annotate(h, (m['final_all_domains'], m['final_last_domain']), fontsize=7)
    ax.set_xlabel('accuracy on all domains at the end (%)')
    ax.set_ylabel('accuracy on the last domain (%)')
    fig.tight_layout()
    fig.savefig(out / 'p5_domain_drift.png', dpi=200)


def main() -> None:
    """Build every available figure and ``tables.md`` under the results directory."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default='results/poster')
    args = parser.parse_args()
    root = Path(args.results)
    out = root / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    md: list[str] = ['# Poster result tables', '']
    p2 = read(root / 'p2_head_swap' / 'runs.csv')
    if p2:
        p2_figure(p2, out, md)
    p3 = list(p2)
    for p in sorted((root / 'p3_backbone_swap').glob('*/runs.csv')):
        p3 += read(p)
    if p3:
        p3_figure(p3, out, md)
    p6 = read(root / 'p6_gamma_dim_selection' / 'grid.csv')
    if p6:
        summary_path = root / 'p6_gamma_dim_selection' / 'summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
        p6_figures(p6, summary, out, md)
    p7 = read(root / 'p7_float32_precision' / 'runs.csv')
    if p7:
        p7_figure(p7, out, md)
    for name, fn in (('p4_class_imbalance', p4_figure), ('p5_domain_drift', p5_figure)):
        path = root / name / 'summary.json'
        if path.exists():
            fn(json.loads(path.read_text(encoding='utf-8')), out, md)
    (out / 'tables.md').write_text('\n'.join(md), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
