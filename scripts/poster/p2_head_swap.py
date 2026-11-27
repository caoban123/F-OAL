"""P2 (limitation W1): swap F-OAL's classifier for other heads on the same frozen features.

Heads: F-OAL (A0: FF + SmoothProjection D=1000 + RLS, gamma=1), NCM (SimpleCIL), SLDA
(Hayes & Kanan 2020) and RanPAC phase 2 (random ReLU features M=10,000 + ridge, lambda
chosen on held-out train data). Same FF features, same class order, same batches, 3 seeds.

W1 is rejected if F-OAL beats both SLDA and RanPAC on >= 2 of 3 datasets, each time by
more than 2 standard deviations of the paired (same seed) difference.

Usage:
    python scripts/poster/p2_head_swap.py --features features --out results/poster/p2_head_swap \
        --heads foal,ncm,slda,ranpac --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.heads import NCMHead, RanPACHead, SLDAHead  # noqa: E402
from src.foal.poster.stream import FOALHead, build_stream, load_split, make_runner  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)


def make_head(name: str, seed: int, device: str, ranpac_m: int = 10000):
    """Instantiate a head by name with the stream seed."""
    if name == 'foal':
        return FOALHead(projection=True, dim=1000, seed=seed, gamma=1.0)
    if name == 'ncm':
        return NCMHead()
    if name == 'slda':
        return SLDAHead()
    if name == 'ranpac':
        return RanPACHead(m=ranpac_m, seed=seed, device=device)
    raise ValueError(name)


def aggregate(rows: list[dict]) -> dict:
    """Mean/std per (dataset, head) and paired differences F-OAL minus head, with the W1 verdict."""
    out: dict = {'per_head': {}, 'paired_vs_foal': {}, 'w1': {}}
    by = {(r['dataset'], r['head'], r['seed']): r for r in rows}
    datasets = sorted({r['dataset'] for r in rows})
    heads = sorted({r['head'] for r in rows})
    beats = 0
    for d in datasets:
        for h in heads:
            vals = [by[(d, h, s)]['a_avg'] for s in SEEDS if (d, h, s) in by]
            lasts = [by[(d, h, s)]['a_last'] for s in SEEDS if (d, h, s) in by]
            if vals:
                out['per_head'][f'{d}/{h}'] = {
                    'a_avg_mean': statistics.mean(vals), 'a_avg_std': statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    'a_last_mean': statistics.mean(lasts), 'a_last_std': statistics.stdev(lasts) if len(lasts) > 1 else 0.0}
            if h != 'foal':
                diffs = [by[(d, 'foal', s)]['a_avg'] - by[(d, h, s)]['a_avg']
                         for s in SEEDS if (d, h, s) in by and (d, 'foal', s) in by]
                if len(diffs) > 1:
                    out['paired_vs_foal'][f'{d}/{h}'] = {'mean': statistics.mean(diffs),
                                                         'std': statistics.stdev(diffs), 'diffs': diffs}
        strong = []
        for h in ('slda', 'ranpac'):
            p = out['paired_vs_foal'].get(f'{d}/{h}')
            strong.append(bool(p) and p['mean'] > 0 and p['mean'] > 2 * p['std'])
        out['w1'][d] = {'foal_clearly_beats_slda_and_ranpac': all(strong)}
        beats += all(strong)
    out['w1']['rejected'] = beats >= 2
    return out


def main() -> None:
    """Run every head on every dataset and seed, write csv/json and offline W&B runs."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p2_head_swap')
    parser.add_argument('--heads', default='foal,ncm,slda,ranpac')
    parser.add_argument('--datasets', default='dtd,aircraft,cifar100')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backbone-tag', default='augreg2_in21k_ft_in1k',
                        help='Cached backbone (P3 reuses this script with other backbones)')
    parser.add_argument('--interpolation', default=None, help='Cached resize (default: A0 of each dataset)')
    parser.add_argument('--normalize', action='store_true', help='Cached features were normalized')
    parser.add_argument('--ranpac-m', type=int, default=10000, help='RanPAC projection size (paper: 10,000)')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'runs.csv'
    rows: list[dict] = []
    if csv_path.exists():  # resume: keep finished runs
        rows = [{**r, 'seed': int(r['seed']), 'a_avg': float(r['a_avg']), 'a_last': float(r['a_last']),
                 'forgetting': float(r['forgetting'])} for r in csv.DictReader(csv_path.open(encoding='utf-8'))]
    done = {(r['dataset'], r['head'], r['seed']) for r in rows}

    for dataset in args.datasets.split(','):
        train = load_split(args.features, dataset, 'train', args.interpolation, args.backbone_tag, args.normalize)
        test = load_split(args.features, dataset, 'test', args.interpolation, args.backbone_tag, args.normalize)
        run = make_runner(train, test, fusion=True)
        for seed in SEEDS:
            stream = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
            for name in args.heads.split(','):
                if (dataset, name, seed) in done:
                    continue
                t0 = time.monotonic()
                head = make_head(name, seed, args.device, args.ranpac_m)
                m = run(head, stream)
                row = {'dataset': dataset, 'backbone': args.backbone_tag, 'head': name, 'seed': seed,
                       'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                       'a_last': round(100 * m['last_accuracy'], 4),
                       'forgetting': round(100 * m['forgetting_past_tasks'], 4),
                       'seconds': round(time.monotonic() - t0, 1),
                       'extra': json.dumps({'lambdas': getattr(head, 'chosen_lambdas', None)})}
                rows.append(row)
                print(json.dumps(row), flush=True)
                if not args.no_wandb:
                    exp = 'P2_head_swap' if args.backbone_tag == 'augreg2_in21k_ft_in1k' else 'P3_backbone_swap'
                    log_run(f'{exp[:2].lower()}_{name}_{dataset}_{args.backbone_tag}_seed{seed}', exp,
                            {'dataset': dataset, 'head': name, 'seed': seed, 'backbone': args.backbone_tag,
                             'features': 'ff', 'interpolation': args.interpolation or 'a0',
                             'normalize': args.normalize},
                            {'a_avg_pct': row['a_avg'], 'a_last_pct': row['a_last'],
                             'forgetting_pct': row['forgetting']}, m['task_matrix'], (dataset, name))
                with csv_path.open('w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    summary = aggregate(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary['w1']))


if __name__ == '__main__':
    main()
