"""P6b (limitation L1): eigenvalue spectrum of Z^T Z after the sigmoid projection.

Sigmoid features are not centered (values around 0.5, no bias term), so Z^T Z has one
eigenvalue far above the rest along the mean direction. The script reports the spectrum
with and without removing the feature mean, the effective degrees of freedom
``df(gamma) = sum s_i / (s_i + gamma)`` for the gamma grid, and saves a log-scale plot.

Usage:
    python scripts/poster/p6b_spectrum.py --features features --dataset aircraft --out results/poster/p6_gamma_dim_selection/spectrum
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.ridge_grid import GAMMAS, project  # noqa: E402
from src.foal.poster.stream import build_stream, load_split  # noqa: E402
from src.foal.projection import SmoothProjection  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402


def main() -> None:
    """Compute raw and centered spectra of Z^T Z on all training samples of the stream."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--dataset', default='aircraft')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dim', type=int, default=1000)
    parser.add_argument('--out', default='results/poster/p6_gamma_dim_selection/spectrum')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = load_split(args.features, args.dataset, 'train')
    test = load_split(args.features, args.dataset, 'test')
    stream = build_stream(args.dataset, args.seed, train.labels.numpy(), test.labels.numpy())
    ids = [i for s in stream.specs for i in s.train_indices]
    weight = SmoothProjection(768, args.dim, seed=args.seed, initialization='official_uniform').weight
    z = project(train.ff[ids], weight, 'cpu')
    mean = z.mean(0)
    raw = torch.linalg.eigvalsh(z.T @ z).flip(0).clamp_min(0).numpy()
    zc = z - mean
    centered = torch.linalg.eigvalsh(zc.T @ zc).flip(0).clamp_min(0).numpy()
    df = {str(g): {'raw': float((raw / (raw + g)).sum()), 'centered': float((centered / (centered + g)).sum())}
          for g in GAMMAS}
    report = {
        'dataset': args.dataset, 'seed': args.seed, 'dim': args.dim, 'n': len(ids),
        'feature_mean_avg': float(mean.mean()), 'feature_mean_min': float(mean.min()),
        'feature_mean_max': float(mean.max()),
        'raw_top5': raw[:5].tolist(), 'centered_top5': centered[:5].tolist(),
        'raw_top1_share_of_trace': float(raw[0] / raw.sum()),
        'raw_eigs_below_1': int((raw < 1).sum()), 'centered_eigs_below_1': int((centered < 1).sum()),
        'raw_condition_number_gamma1': float((raw[0] + 1) / (raw[-1] + 1)),
        'df': df,
    }
    np.savez(out / f'spectrum_{args.dataset}_seed{args.seed}_D{args.dim}.npz', raw=raw, centered=centered)
    (out / f'{args.dataset}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy(np.arange(1, len(raw) + 1), raw + 1e-12, label='Z^T Z (raw sigmoid features)')
        ax.semilogy(np.arange(1, len(centered) + 1), centered + 1e-12, label='mean removed')
        for g in (1.0, 100.0):
            ax.axhline(g, ls='--', lw=0.8, color='gray')
            ax.text(len(raw) * 0.98, g * 1.2, f'gamma={g:g}', ha='right', fontsize=8, color='gray')
        ax.set_xlabel('eigenvalue index')
        ax.set_ylabel('eigenvalue')
        ax.set_title(f'{args.dataset}: spectrum of Z^T Z (n={len(ids)}, D={args.dim})')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'spectrum_{args.dataset}.png', dpi=150)
    except ImportError:
        pass
    print(json.dumps({k: v for k, v in report.items() if k != 'df'}, indent=2))
    if not args.no_wandb:
        log_run(f'p6b_{args.dataset}_seed{args.seed}_D{args.dim}', 'P6_gamma_dim_selection',
                {'dataset': args.dataset, 'seed': args.seed, 'dim': args.dim},
                {k: v for k, v in report.items() if isinstance(v, (int, float))}, None, (args.dataset,))


if __name__ == '__main__':
    main()
