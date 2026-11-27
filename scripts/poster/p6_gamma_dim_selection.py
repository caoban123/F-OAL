"""P6 (limitation L1): gamma x D grid, test-picked vs validation-picked, and GCV.

For each dataset, seed and projection size D, F-OAL is solved in closed form for every
gamma (see ``src/foal/poster/ridge_grid.py``). Two selection rules are compared:

(A) the paper's: the (gamma, D) with the best A_avg on the test set;
(B) online-legal: the (gamma, D) with the best accuracy on 20% of task 1's training data,
    fitted on the other 80% (ties broken toward the paper default gamma=1, D=1000).

Optimism = A_avg(A) - A_avg(B). L1 is rejected if the optimism is below one standard
deviation (over seeds) on both FGVC-Aircraft and DTD. P6 adds a run whose gamma is picked
per task by GCV from streaming statistics only.

Usage:
    python scripts/poster/p6_gamma_dim_selection.py --features features --out results/poster/p6_gamma_dim_selection --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.ridge_grid import DIMS, GAMMAS, sweep, validation_scores  # noqa: E402
from src.foal.poster.stream import build_stream, load_split  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)
FIELDS = ['dataset', 'seed', 'dim', 'gamma', 'a_avg', 'a_last', 'forgetting', 'val_acc', 'gcv_gammas']


def analyse(rows: list[dict]) -> dict:
    """Selection (A) vs (B), optimism per seed, GCV vs default, and the L1 verdict."""
    out: dict = {}
    grid = [r for r in rows if r['gamma'] != 'gcv']
    for d in sorted({r['dataset'] for r in rows}):
        per_seed = []
        for s in SEEDS:
            g = [r for r in grid if r['dataset'] == d and r['seed'] == s]
            if not g:
                continue
            best_test = max(g, key=lambda r: r['a_avg'])
            top_val = max(r['val_acc'] for r in g)
            tied = [r for r in g if r['val_acc'] >= top_val - 1e-12]
            pick_val = min(tied, key=lambda r: abs(math.log10(float(r['gamma']))) + abs(math.log10(r['dim'] / 1000)))
            default = next(r for r in g if float(r['gamma']) == 1.0 and r['dim'] == 1000)
            gcv = next((r for r in rows if r['dataset'] == d and r['seed'] == s and r['gamma'] == 'gcv'
                        and r['dim'] == 1000), None)
            per_seed.append({
                'seed': s,
                'test_pick': {'gamma': best_test['gamma'], 'dim': best_test['dim'], 'a_avg': best_test['a_avg']},
                'val_pick': {'gamma': pick_val['gamma'], 'dim': pick_val['dim'], 'a_avg': pick_val['a_avg'],
                             'val_acc': pick_val['val_acc'], 'ties': len(tied)},
                'default': default['a_avg'],
                'gcv_d1000': gcv['a_avg'] if gcv else None,
                'optimism': best_test['a_avg'] - pick_val['a_avg'],
                'test_pick_minus_default': best_test['a_avg'] - default['a_avg'],
            })
        opt = [p['optimism'] for p in per_seed]
        out[d] = {'per_seed': per_seed,
                  'optimism_mean': statistics.mean(opt) if opt else None,
                  'optimism_std': statistics.stdev(opt) if len(opt) > 1 else None,
                  'a_avg_std_over_seeds_default': statistics.stdev([p['default'] for p in per_seed])
                  if len(per_seed) > 1 else None}
    small = [d for d in ('aircraft', 'dtd') if d in out and out[d]['optimism_mean'] is not None]
    out['w2_rejected'] = bool(small) and all(
        out[d]['optimism_mean'] < (out[d]['a_avg_std_over_seeds_default'] or 0) for d in small)
    return out


def main() -> None:
    """Run the grid for every dataset/seed/D, then write ``grid.csv`` and ``summary.json``."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p6_gamma_dim_selection')
    parser.add_argument('--datasets', default='dtd,aircraft,cifar100')
    parser.add_argument('--dims', default=','.join(str(d) for d in DIMS))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'grid.csv'
    rows: list[dict] = []
    if csv_path.exists():
        for r in csv.DictReader(csv_path.open(encoding='utf-8')):
            rows.append({**r, 'seed': int(r['seed']), 'dim': int(r['dim']), 'a_avg': float(r['a_avg']),
                         'a_last': float(r['a_last']), 'forgetting': float(r['forgetting']),
                         'val_acc': float(r['val_acc']) if r['val_acc'] else None})
    done = {(r['dataset'], r['seed'], r['dim']) for r in rows}

    for dataset in args.datasets.split(','):
        train = load_split(args.features, dataset, 'train')
        test = load_split(args.features, dataset, 'test')
        for seed in SEEDS:
            stream = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
            for dim in (int(x) for x in args.dims.split(',')):
                if (dataset, seed, dim) in done:
                    continue
                t0 = time.monotonic()
                res = sweep(stream, train.ff, train.labels, test.ff, dim=dim, seed=seed, device=args.device)
                val = validation_scores(stream, train.ff, train.labels, dim=dim, seed=seed, device=args.device)
                new = []
                for g in GAMMAS:
                    m = res.summary(g)
                    new.append({'dataset': dataset, 'seed': seed, 'dim': dim, 'gamma': str(g),
                                'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                                'a_last': round(100 * m['last_accuracy'], 4),
                                'forgetting': round(100 * m['forgetting_past_tasks'], 4),
                                'val_acc': round(100 * val[g], 4), 'gcv_gammas': ''})
                m = res.summary(None)
                new.append({'dataset': dataset, 'seed': seed, 'dim': dim, 'gamma': 'gcv',
                            'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                            'a_last': round(100 * m['last_accuracy'], 4),
                            'forgetting': round(100 * m['forgetting_past_tasks'], 4),
                            'val_acc': None, 'gcv_gammas': json.dumps([round(g, 6) for g in res.gcv_gammas])})
                rows.extend(new)
                print(f'{dataset} seed {seed} D {dim}: {time.monotonic() - t0:.0f}s', flush=True)
                if not args.no_wandb:
                    log_run(f'p6_{dataset}_seed{seed}_D{dim}', 'P6_gamma_dim_selection',
                            {'dataset': dataset, 'seed': seed, 'dim': dim, 'gammas': list(GAMMAS)},
                            {f'a_avg_pct/gamma_{r["gamma"]}': r['a_avg'] for r in new}
                            | {f'val_acc_pct/gamma_{r["gamma"]}': r['val_acc'] for r in new if r['val_acc'] is not None},
                            None, (dataset,))
                with csv_path.open('w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    w.writeheader()
                    w.writerows(rows)
    summary = analyse(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({d: {k: v for k, v in s.items() if k != 'per_seed'} if isinstance(s, dict) else s
                      for d, s in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
