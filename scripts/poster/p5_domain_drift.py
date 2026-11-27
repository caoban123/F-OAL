"""P5 (L3): F-OAL cannot forget, so it cannot follow drifting data.

F-OAL equals ridge regression on *all* data seen, every sample with the same weight; the
paper only studies class-incremental streams (new classes, fixed domain). Here the 40 DTD
classes of the reproduction stay fixed while the image domain drifts, in this order:

    clean -> blur -> noise -> gray -> lowres

(features cached by ``extract_features.py --corruption``). Each domain is one stage of
the stream: its 1,600 training images (same 40 images per class as the class-incremental
DTD stream of each seed) in shuffled mini-batches of 10. After every stage all heads are
tested on the test images of every domain, giving a 5 x 5 accuracy matrix.

Heads: F-OAL; F-OAL with a forgetting factor ``lam`` per mini-batch (``ForgettingRidgeHead``;
``lam = 0.99`` is the pre-registered main setting, the others are a sensitivity grid);
NCM; SLDA.

Reported per run: accuracy on the current domain after each stage (mean), final accuracy
on the last domain, final mean over all domains, and the mean over stages of the mean
over seen domains.

L3 stands if, on the last domain at the end, ``lam = 0.99`` beats F-OAL by >= 2 points while
its final mean over all domains is at most 1 point lower (means over 3 seeds).

Usage:
    python scripts/poster/p5_domain_drift.py --features features --out results/poster/p5_domain_drift
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.poster.p2_head_swap import make_head  # noqa: E402
from src.foal.poster.heads import ForgettingRidgeHead  # noqa: E402
from src.foal.poster.stream import DEFAULT_BACKBONE_TAG, build_stream, load_split  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)
DOMAINS = ('clean', 'blur', 'noise', 'gray', 'lowres')
MAIN_LAM = 0.99


def domain_tag(domain: str) -> str:
    """Backbone tag in the cached file name of one domain."""
    return DEFAULT_BACKBONE_TAG if domain == 'clean' else f'{DEFAULT_BACKBONE_TAG}_{domain}'


def run_drift(head, seed: int, train: dict, test: dict, train_ids: list[int], test_ids: list[int],
              mapping: dict, labels_train: torch.Tensor, labels_test: torch.Tensor, batch_size: int = 10) -> list:
    """Train one pass per domain in order; return acc[stage][domain] (fractions)."""
    y_tr = torch.tensor([mapping[int(v)] for v in labels_train[train_ids]])
    y_te = torch.tensor([mapping[int(v)] for v in labels_test[test_ids]])
    head.start_task(len(mapping), 0)
    matrix = []
    for k, dom in enumerate(DOMAINS):
        gen = torch.Generator().manual_seed(seed + k)
        loader = DataLoader(TensorDataset(train[dom][train_ids], y_tr), batch_size=batch_size,
                            shuffle=True, generator=gen)
        for xb, yb in loader:
            head.fit_batch(xb, yb)
        head.end_task()
        matrix.append([float((head.scores(test[d][test_ids]).argmax(1).cpu() == y_te).float().mean())
                       for d in DOMAINS])
    return matrix


def metrics(matrix: list[list[float]]) -> dict:
    """Summaries of the stage x domain accuracy matrix (percent)."""
    n = len(matrix)
    return {'current_domain_mean': 100 * statistics.mean(matrix[k][k] for k in range(n)),
            'final_last_domain': 100 * matrix[-1][-1],
            'final_all_domains': 100 * statistics.mean(matrix[-1]),
            'seen_domains_avg': 100 * statistics.mean(statistics.mean(matrix[k][:k + 1]) for k in range(n))}


def analyse(rows: list[dict]) -> dict:
    """Mean over seeds per head and the L3 verdict."""
    by: dict = {}
    for r in rows:
        by.setdefault(r['head'], []).append(r)
    agg = {h: {m: statistics.mean(float(r[m]) for r in rs) for m in
               ('current_domain_mean', 'final_last_domain', 'final_all_domains', 'seen_domains_avg')}
           for h, rs in by.items()}
    main = f'foal_lam{MAIN_LAM:g}'
    verdict = {}
    if 'foal' in agg and main in agg:
        gain = agg[main]['final_last_domain'] - agg['foal']['final_last_domain']
        loss = agg['foal']['final_all_domains'] - agg[main]['final_all_domains']
        verdict = {'last_domain_gain': gain, 'all_domains_loss': loss, 'stands': bool(gain >= 2 and loss <= 1)}
    return {'per_head': agg, 'w6': verdict}


def main() -> None:
    """Run every head and seed on the drifting DTD stream; write csv/json (resumable)."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p5_domain_drift')
    parser.add_argument('--lams', default='0.999,0.995,0.99,0.98')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'runs.csv'
    rows = list(csv.DictReader(csv_path.open(encoding='utf-8'))) if csv_path.exists() else []
    done = {(r['head'], int(r['seed'])) for r in rows}

    train = {d: load_split(args.features, 'dtd', 'train', backbone_tag=domain_tag(d)) for d in DOMAINS}
    test = {d: load_split(args.features, 'dtd', 'test', backbone_tag=domain_tag(d)) for d in DOMAINS}
    labels_train, labels_test = train['clean'].labels, test['clean'].labels
    for d in DOMAINS:  # every domain must be the same images in the same order
        assert torch.equal(train[d].labels, labels_train) and torch.equal(test[d].labels, labels_test), d
    xtr = {d: train[d].ff for d in DOMAINS}
    xte = {d: test[d].ff for d in DOMAINS}
    heads = ['foal', *(f'foal_lam{float(l):g}' for l in args.lams.split(',')), 'ncm', 'slda']

    for seed in SEEDS:
        stream = build_stream('dtd', seed, labels_train.numpy(), labels_test.numpy())
        train_ids = sorted(i for s in stream.specs for i in s.train_indices)
        test_ids = list(stream.specs[-1].seen_test_indices)
        for name in heads:
            if (name, seed) in done:
                continue
            t0 = time.monotonic()
            if name.startswith('foal_lam'):
                head = ForgettingRidgeHead(seed=seed, lam=float(name[len('foal_lam'):]))
            else:
                head = make_head(name, seed, 'cpu')
            matrix = run_drift(head, seed, xtr, xte, train_ids, test_ids, stream.mapping, labels_train, labels_test)
            row = {'head': name, 'seed': seed, 'n_train_per_domain': len(train_ids), 'n_test': len(test_ids),
                   **{k: round(v, 4) for k, v in metrics(matrix).items()},
                   'seconds': round(time.monotonic() - t0, 1),
                   'matrix': json.dumps([[round(100 * a, 2) for a in row] for row in matrix])}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if not args.no_wandb:
                log_run(f'p5_{name}_dtd_drift_seed{seed}', 'P5_domain_drift',
                        {'dataset': 'dtd', 'head': name, 'seed': seed, 'domains': list(DOMAINS)},
                        {k: row[k] for k in ('current_domain_mean', 'final_last_domain', 'final_all_domains',
                                              'seen_domains_avg')}, matrix, ('dtd', name))
            with csv_path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    summary = analyse(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
