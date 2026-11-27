"""P4 (W2): class-imbalanced streams. Every RLS sample weighs the same, so frequent
classes dominate the ridge solution; F-OAL was only evaluated on balanced streams.

The class-incremental stream of the reproduction is kept (same class order, tasks and
batches); only the training samples are subsampled per class with an exponential
profile ``n_c = n_avail_c * rho^(-rank/(R-1))``:

* ``intra``: rank = a seeded random permutation of all classes, so every task mixes
  frequent and rare classes (long-tailed CIL);
* ``task``: rank follows the task index, earlier tasks are smaller than later ones
  (``rank = T-1-task``).

The test set stays balanced. Heads: F-OAL, F-OAL + AIR-style class re-weighting
(``BalancedRidgeHead``), NCM, SLDA, RanPAC. Besides A_avg/A_last, the final per-class
accuracy is stored, so accuracy on the frequent / middle / rare third of the classes
can be compared with the balanced stream (rho = 1) on the same class grouping.

Usage:
    python scripts/poster/p4_class_imbalance.py --features features --out results/poster/p4_class_imbalance \
        --datasets aircraft,cifar100 --rhos 1,10,50,100
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.poster.p2_head_swap import make_head  # noqa: E402
from src.foal.poster.heads import BalancedRidgeHead  # noqa: E402
from src.foal.poster.stream import Stream, build_stream, load_split, make_runner  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)
PROFILES = ('intra', 'task')


def class_rank(stream: Stream, profile: str) -> dict[int, float]:
    """Rank in [0, 1] of each original class (0 = most frequent, 1 = rarest)."""
    classes = list(stream.order)
    if profile == 'intra':
        perm = np.random.default_rng(stream.seed + 7).permutation(len(classes))
        return {c: float(perm[i]) / (len(classes) - 1) for i, c in enumerate(classes)}
    task_of = {c: spec.task_id for spec in stream.specs for c in spec.new_original_labels}
    last = max(task_of.values())
    return {c: (last - task_of[c]) / last for c in classes}


def imbalanced_stream(stream: Stream, train_labels: np.ndarray, rho: float, profile: str) -> tuple[Stream, dict]:
    """Subsample each class to ``max(1, round(n_avail * rho^-rank))`` training samples."""
    rank = class_rank(stream, profile)
    rng = np.random.default_rng(stream.seed + 11)
    specs, kept = [], {}
    for spec in stream.specs:
        ids = np.asarray(spec.train_indices)
        keep: list[int] = []
        for c in spec.new_original_labels:
            cls = ids[train_labels[ids] == c]
            n = max(1, int(round(len(cls) * rho ** (-rank[c]))))
            keep += rng.permutation(cls)[:n].tolist()
            kept[c] = n
        specs.append(dataclasses.replace(spec, train_indices=tuple(sorted(keep))))
    return dataclasses.replace(stream, specs=specs), kept


def per_class_accuracy(head, stream: Stream, test: torch.Tensor) -> dict[int, float]:
    """Final accuracy of every original class on the balanced test set."""
    labels = torch.as_tensor(stream.test_labels)
    pred = torch.cat([head.scores(test[s:s + 4096]).argmax(1).cpu() for s in range(0, len(test), 4096)])
    mapped = stream.mapped(labels)
    return {int(c): float((pred[labels == c] == mapped[labels == c]).float().mean()) for c in stream.order}


def group_accuracy(per_class: dict, rank: dict[int, float]) -> dict[str, float]:
    """Mean accuracy on the frequent / middle / rare third of the classes (by rank)."""
    ordered = sorted(per_class, key=lambda c: rank[c])
    third = len(ordered) // 3
    groups = {'many': ordered[:third], 'medium': ordered[third:-third], 'few': ordered[-third:]}
    return {g: 100 * statistics.mean(per_class[c] for c in cs) for g, cs in groups.items()}


def analyse(rows: list[dict], train_labels: dict, features: str) -> dict:
    """Group accuracies per profile, drops vs rho = 1, and the W2 verdict.

    W2 stands if at rho = 100 (intra profile) the rare-class accuracy of F-OAL drops (vs the
    balanced stream) by at least 5 points more than NCM's, and AIR-style re-weighting wins
    back at least half of F-OAL's drop. Means over seeds, per dataset.
    """
    out: dict = {}
    for d in sorted({r['dataset'] for r in rows}):
        out[d] = {}
        for profile in PROFILES:
            table: dict = {}
            for r in rows:
                if r['dataset'] != d or (r['profile'] not in (profile, 'balanced')):
                    continue
                stream = build_stream(d, int(r['seed']), train_labels[d], TEST_LABELS[d])
                rank = class_rank(stream, profile)
                pc = {int(k): v for k, v in json.loads(r['per_class']).items()}
                g = group_accuracy(pc, rank)
                key = (r['head'], float(r['rho']))
                table.setdefault(key, []).append({'a_avg': float(r['a_avg']), 'a_last': float(r['a_last']), **g})
            agg = {f'{h}/rho{rho:g}': {m: statistics.mean(v[m] for v in vals) for m in vals[0]}
                   for (h, rho), vals in table.items()}
            out[d][profile] = agg
        drop = lambda h: (out[d]['intra'].get(f'{h}/rho1', {}).get('few', np.nan)  # noqa: E731
                          - out[d]['intra'].get(f'{h}/rho100', {}).get('few', np.nan))
        foal, ncm, air = drop('foal'), drop('ncm'), drop('foal_air')
        out[d]['w5'] = {'few_drop_foal': foal, 'few_drop_ncm': ncm, 'few_drop_foal_air': air,
                        'weakness_stands': bool(foal - ncm >= 5),
                        'reweighting_recovers_half': bool((foal - air) >= 0.5 * foal),
                        'stands': bool(foal - ncm >= 5 and (foal - air) >= 0.5 * foal)}
    return out


TEST_LABELS: dict = {}


def main() -> None:
    """Run every (dataset, seed, profile, rho, head) and write csv/json (resumable)."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p4_class_imbalance')
    parser.add_argument('--datasets', default='aircraft,cifar100')
    parser.add_argument('--rhos', default='1,10,50,100')
    parser.add_argument('--heads', default='foal,foal_air,ncm,slda,ranpac')
    parser.add_argument('--ranpac-rhos', default='1,100', help='RanPAC is slow on CPU: only these rhos')
    parser.add_argument('--analyse-only', action='store_true')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'runs.csv'
    rows = list(csv.DictReader(csv_path.open(encoding='utf-8'))) if csv_path.exists() else []
    done = {(r['dataset'], int(r['seed']), r['profile'], float(r['rho']), r['head']) for r in rows}
    ranpac_rhos = {float(x) for x in args.ranpac_rhos.split(',')}
    train_labels = {}

    for dataset in args.datasets.split(','):
        train = load_split(args.features, dataset, 'train')
        test = load_split(args.features, dataset, 'test')
        train_labels[dataset] = train.labels.numpy()
        TEST_LABELS[dataset] = test.labels.numpy()
        if args.analyse_only:
            continue
        run = make_runner(train, test, fusion=True)
        for seed in SEEDS:
            base = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
            for rho in map(float, args.rhos.split(',')):
                for profile in (('balanced',) if rho == 1 else PROFILES):
                    stream, kept = (base, None) if rho == 1 else \
                        imbalanced_stream(base, train.labels.numpy(), rho, profile)
                    n_train = sum(len(s.train_indices) for s in stream.specs)
                    for name in args.heads.split(','):
                        if (dataset, seed, profile, rho, name) in done:
                            continue
                        if name == 'ranpac' and rho not in ranpac_rhos:
                            continue
                        t0 = time.monotonic()
                        head = BalancedRidgeHead(seed=seed) if name == 'foal_air' else make_head(name, seed, 'cpu')
                        m = run(head, stream)
                        pc = per_class_accuracy(head, stream, test.features(True))
                        row = {'dataset': dataset, 'seed': seed, 'profile': profile, 'rho': rho, 'head': name,
                               'n_train': n_train, 'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                               'a_last': round(100 * m['last_accuracy'], 4),
                               'forgetting': round(100 * m['forgetting_past_tasks'], 4),
                               'seconds': round(time.monotonic() - t0, 1),
                               'per_class': json.dumps({k: round(v, 4) for k, v in pc.items()})}
                        rows.append(row)
                        print(json.dumps({k: v for k, v in row.items() if k != 'per_class'}), flush=True)
                        if not args.no_wandb:
                            log_run(f'p4_{name}_{dataset}_{profile}_rho{rho:g}_seed{seed}', 'P4_class_imbalance',
                                    {k: row[k] for k in ('dataset', 'seed', 'profile', 'rho', 'head', 'n_train')},
                                    {'a_avg_pct': row['a_avg'], 'a_last_pct': row['a_last'],
                                     'forgetting_pct': row['forgetting']}, m['task_matrix'], (dataset, name))
                        with csv_path.open('w', newline='', encoding='utf-8') as f:
                            w = csv.DictWriter(f, fieldnames=list(rows[0]))
                            w.writeheader()
                            w.writerows(rows)
    summary = analyse(rows, train_labels, args.features)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({d: s['w5'] for d, s in summary.items()}))


if __name__ == '__main__':
    main()
