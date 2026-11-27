"""P7 (L2): does "RLS = joint ridge" survive float32 arithmetic?

F-OAL's weight-invariance (recursive solution == ridge on all data seen) is exact in
exact arithmetic. The official code (``agents/FOAL.py`` @ 73e4ac1) keeps ``R`` and ``W``
in float64 on the GPU and updates ``R`` with a pseudo-inverse, without re-symmetrizing.
This script replays the stream from cached features with the official update in float32
and float64 and compares every run with the closed-form ridge solution (float64):

* ``w_rel_err``: ``||W_rls - W_ridge|| / ||W_ridge||`` after each task;
* ``r_inv_residual``: ``||R (G + gamma I) - I||_F / sqrt(D)`` after the last task;
* ``r_asym``: ``||R - R^T|| / ||R||``; ``r_min_eig``: smallest eigenvalue of sym(R);
* ``a_avg``/``a_last`` of the float32 and float64 runs.

Projected rows are computed once in float64 so both precisions see the same inputs;
the float32 run casts them before the update (as a float32 GPU run would).

Usage:
    python scripts/poster/p7_float32_precision.py --features features --out results/poster/p7_float32_precision \
        --datasets aircraft --dims 1000,5000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.stream import build_stream, load_split, make_runner  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402
from src.foal.projection import SmoothProjection  # noqa: E402

DTYPES = {'float32': torch.float32, 'float64': torch.float64}


class PrecisionRLSHead:
    """F-OAL RLS in a chosen precision, next to an exact float64 ridge reference.

    Args:
        dim: Projection size D.
        seed: Seed of the SmoothProjection (same as F-OAL).
        gamma: Ridge parameter (``R_0 = I / gamma``).
        dtype: Precision of ``R``, ``W`` and the update.
        form: ``official`` (pinverse, no symmetrization, as ``agents/FOAL.py``) or
            ``symmetric`` (Woodbury solve + re-symmetrized ``R``, as ``src/foal/rls.py``).
        feature_dim: Input feature size (768).
    """

    def __init__(self, dim: int, seed: int, gamma: float, dtype: torch.dtype, form: str = 'official',
                 feature_dim: int = 768):
        proj = SmoothProjection(feature_dim, dim, seed=seed, initialization='official_uniform')
        self.P = proj.weight.detach().double()
        self.dtype, self.gamma, self.form = dtype, gamma, form
        self.R = torch.eye(dim, dtype=dtype) / gamma
        self.W = torch.zeros((dim, 0), dtype=dtype)
        self.G = torch.zeros((dim, dim), dtype=torch.float64)
        self.C = torch.zeros((dim, 0), dtype=torch.float64)
        self.errors: list[float] = []
        self.finite = True

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """SmoothProjection in float64 (identical rows for both precisions)."""
        return torch.sigmoid(x.double() @ self.P)

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Add output columns for the new classes."""
        new = total_classes - self.W.shape[1]
        if new > 0:
            self.W = torch.cat([self.W, torch.zeros((self.W.shape[0], new), dtype=self.dtype)], 1)
            self.C = torch.cat([self.C, torch.zeros((self.C.shape[0], new), dtype=torch.float64)], 1)

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """One RLS update in ``self.dtype``; the float64 sufficient statistics are kept aside."""
        h64 = self.transform(x)
        y64 = torch.nn.functional.one_hot(y, self.W.shape[1]).double()
        self.G += h64.T @ h64
        self.C += h64.T @ y64
        H, Y = h64.to(self.dtype), y64.to(self.dtype)
        eye = torch.eye(H.shape[0], dtype=self.dtype)
        if self.form == 'official':
            # agents/FOAL.py: R = R - R H^T pinv(I + H R H^T) H R; W = W + R H^T (Y - H W)
            self.R = self.R - self.R @ H.T @ torch.linalg.pinv(eye + H @ self.R @ H.T) @ H @ self.R
            self.W = self.W + self.R @ H.T @ (Y - H @ self.W)
        else:
            K = self.R @ H.T
            gain = torch.linalg.solve(eye + H @ K, K.T).T
            self.W = self.W + gain @ (Y - H @ self.W)
            self.R = self.R - gain @ K.T
            self.R = 0.5 * (self.R + self.R.T)
        if self.finite and not (torch.isfinite(self.W).all() and torch.isfinite(self.R).all()):
            self.finite = False

    def ridge(self) -> torch.Tensor:
        """Closed-form ridge on all rows seen so far (float64)."""
        eye = torch.eye(self.G.shape[0], dtype=torch.float64)
        return torch.linalg.solve(self.G + self.gamma * eye, self.C)

    def end_task(self) -> None:
        """Record the relative distance between the recursive and the closed-form solution."""
        ref = self.ridge()
        err = float(torch.linalg.norm(self.W.double() - ref) / torch.linalg.norm(ref))
        self.errors.append(err if math.isfinite(err) else float('inf'))

    def r_stats(self) -> dict:
        """Inverse residual, asymmetry and smallest eigenvalue of ``R`` after the stream."""
        R = self.R.double()
        d = R.shape[0]
        A = self.G + self.gamma * torch.eye(d, dtype=torch.float64)
        if not torch.isfinite(R).all():
            return {'r_inv_residual': float('inf'), 'r_asym': float('inf'), 'r_min_eig': float('nan')}
        return {'r_inv_residual': float(torch.linalg.norm(R @ A - torch.eye(d, dtype=torch.float64)) / d ** 0.5),
                'r_asym': float(torch.linalg.norm(R - R.T) / torch.linalg.norm(R)),
                'r_min_eig': float(torch.linalg.eigvalsh(0.5 * (R + R.T))[0])}

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Scores in the head's precision (NaN scores count as wrong)."""
        s = self.transform(x).to(self.dtype) @ self.W
        return torch.nan_to_num(s, nan=-float('inf'))


def main() -> None:
    """Run the float32/float64 grid and append rows to ``runs.csv`` (resumable)."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p7_float32_precision')
    parser.add_argument('--datasets', default='aircraft')
    parser.add_argument('--seeds', default='42,123,2026')
    parser.add_argument('--dims', default='1000')
    parser.add_argument('--gammas', default='0.001,0.01,0.1,1')
    parser.add_argument('--dtypes', default='float32,float64')
    parser.add_argument('--forms', default='official')
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'runs.csv'
    rows = list(csv.DictReader(csv_path.open(encoding='utf-8'))) if csv_path.exists() else []
    key = lambda r: (r['dataset'], str(r['seed']), str(r['dim']), str(float(r['gamma'])), r['dtype'],  # noqa: E731
                     r['form'], str(r['batch_size']))
    done = {key(r) for r in rows}
    torch.set_num_threads(max(1, torch.get_num_threads()))

    for dataset in args.datasets.split(','):
        train = load_split(args.features, dataset, 'train')
        test = load_split(args.features, dataset, 'test')
        run = make_runner(train, test, fusion=True)
        for seed in map(int, args.seeds.split(',')):
            stream = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
            for dim in map(int, args.dims.split(',')):
                for gamma in map(float, args.gammas.split(',')):
                    for form in args.forms.split(','):
                        for dt in args.dtypes.split(','):
                            row = {'dataset': dataset, 'seed': seed, 'dim': dim, 'gamma': gamma, 'dtype': dt,
                                   'form': form, 'batch_size': args.batch_size}
                            if key({k: str(v) for k, v in row.items()}) in done:
                                continue
                            t0 = time.monotonic()
                            head = PrecisionRLSHead(dim, seed, gamma, DTYPES[dt], form)
                            m = run(head, stream, batch_size=args.batch_size)
                            row.update({'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                                        'a_last': round(100 * m['last_accuracy'], 4),
                                        'w_rel_err_final': head.errors[-1], 'w_rel_err_max': max(head.errors),
                                        'finite': head.finite, **head.r_stats(),
                                        'seconds': round(time.monotonic() - t0, 1),
                                        'w_rel_err_per_task': json.dumps([float(f'{e:.3e}') for e in head.errors])})
                            rows.append(row)
                            print(json.dumps(row), flush=True)
                            if not args.no_wandb:
                                log_run(f'p7_{dataset}_D{dim}_g{gamma:g}_{dt}_{form}_b{args.batch_size}_seed{seed}',
                                        'P7_float32_precision', {k: row[k] for k in ('dataset', 'seed', 'dim', 'gamma', 'dtype', 'form',
                                                                     'batch_size')},
                                        {'a_avg_pct': row['a_avg'], 'a_last_pct': row['a_last'],
                                         'w_rel_err_final': row['w_rel_err_final'],
                                         'r_inv_residual': row['r_inv_residual']},
                                        m['task_matrix'], (dataset, dt))
                            with csv_path.open('w', newline='', encoding='utf-8') as f:
                                fields = list(dict.fromkeys(k for r in rows for k in r))
                                w = csv.DictWriter(f, fieldnames=fields)
                                w.writeheader()
                                w.writerows(rows)


if __name__ == '__main__':
    main()
