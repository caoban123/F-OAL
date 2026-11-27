"""P8 (L3, real drift): the label of half the classes changes in the middle of the stream.

P5 drifts only the image domain, and there old data still helps (same labels). The
argument behind L3 is about *real* drift, a change of P(y | x): F-OAL equals ridge on all
data seen with equal weights, so it cannot drop an outdated labelling. This stress test,
added after P5 rejected the domain-drift version, makes that drift explicit on clean DTD
features:

* stage 1: the first 20 training images of each of the 40 classes, original labels;
* stage 2: the other 20 images per class, but 20 randomly chosen classes (per seed) are
  relabelled by a cyclic shift among themselves (class a -> b, b -> c, ...).

After each stage every head is tested on the full test set under the labelling of that
stage. Reported: final accuracy under the new labelling (all classes, relabelled classes,
unchanged classes) and stage-1 accuracy.

L3 (real drift) stands if, at the end, F-OAL with a forgetting factor ``lam = 0.99`` beats
F-OAL by >= 2 points under the new labelling (mean over 3 seeds); fixed before running.

Usage:
    python scripts/poster/p8_label_swap.py --features features --out results/poster/p8_label_swap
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
from src.foal.poster.stream import build_stream, load_split  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)
MAIN_LAM = 0.99


def relabel_map(n_classes: int, seed: int) -> tuple[dict[int, int], list[int]]:
    """Cyclic shift among half of the (mapped) classes; identity for the others."""
    rng = np.random.default_rng(seed + 31)
    swapped = sorted(rng.choice(n_classes, n_classes // 2, replace=False).tolist())
    new = {c: c for c in range(n_classes)}
    for i, c in enumerate(swapped):
        new[c] = swapped[(i + 1) % len(swapped)]
    return new, swapped


def main() -> None:
    """Run every head and seed on the two-stage relabelled DTD stream."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p8_label_swap')
    parser.add_argument('--lams', default='0.999,0.995,0.99,0.98')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = load_split(args.features, 'dtd', 'train'), load_split(args.features, 'dtd', 'test')
    heads = ['foal', *(f'foal_lam{float(l):g}' for l in args.lams.split(',')), 'ncm', 'slda']
    rows = []
    for seed in SEEDS:
        stream = build_stream('dtd', seed, train.labels.numpy(), test.labels.numpy())
        ids = sorted(i for s in stream.specs for i in s.train_indices)
        y_all = torch.tensor([stream.mapping[int(train.labels[i])] for i in ids])
        rng = np.random.default_rng(seed + 17)
        stage = {1: [], 2: []}
        for c in range(len(stream.mapping)):
            cls = np.asarray(ids)[(y_all == c).numpy()]
            cls = rng.permutation(cls)
            stage[1] += cls[:len(cls) // 2].tolist()
            stage[2] += cls[len(cls) // 2:].tolist()
        new, swapped = relabel_map(len(stream.mapping), seed)
        test_ids = list(stream.specs[-1].seen_test_indices)
        y_test_old = torch.tensor([stream.mapping[int(test.labels[i])] for i in test_ids])
        y_test_new = torch.tensor([new[int(c)] for c in y_test_old])
        is_swapped = torch.tensor([int(c) in swapped for c in y_test_old])
        for name in heads:
            t0 = time.monotonic()
            head = (ForgettingRidgeHead(seed=seed, lam=float(name[len('foal_lam'):]))
                    if name.startswith('foal_lam') else make_head(name, seed, 'cpu'))
            head.start_task(len(stream.mapping), 0)
            res = {}
            for k in (1, 2):
                xs = train.ff[stage[k]]
                ys = torch.tensor([stream.mapping[int(train.labels[i])] for i in stage[k]])
                if k == 2:
                    ys = torch.tensor([new[int(c)] for c in ys])
                loader = DataLoader(TensorDataset(xs, ys), batch_size=10, shuffle=True,
                                    generator=torch.Generator().manual_seed(seed + k))
                for xb, yb in loader:
                    head.fit_batch(xb, yb)
                head.end_task()
                pred = head.scores(test.ff[test_ids]).argmax(1).cpu()
                target = y_test_old if k == 1 else y_test_new
                ok = (pred == target).float()
                res[f'stage{k}_all'] = 100 * float(ok.mean())
                if k == 2:
                    res['stage2_relabelled'] = 100 * float(ok[is_swapped].mean())
                    res['stage2_unchanged'] = 100 * float(ok[~is_swapped].mean())
                    res['stage2_predicts_old_label'] = 100 * float((pred[is_swapped] == y_test_old[is_swapped]).float().mean())
            row = {'head': name, 'seed': seed, **{k: round(v, 4) for k, v in res.items()},
                   'seconds': round(time.monotonic() - t0, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if not args.no_wandb:
                log_run(f'p8_{name}_dtd_label_swap_seed{seed}', 'P8_label_swap',
                        {'dataset': 'dtd', 'head': name, 'seed': seed, 'drift': 'label_swap_half'},
                        res, None, ('dtd', name, 'label_swap'))
    with (out / 'runs.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k.startswith('stage')]
    per = {h: {k: statistics.mean(r[k] for r in rows if r['head'] == h) for k in keys} for h in heads}
    gain = per[f'foal_lam{MAIN_LAM:g}']['stage2_all'] - per['foal']['stage2_all']
    summary = {'per_head': per, 'w6_real_drift': {'gain_lam099_vs_foal': gain, 'stands': bool(gain >= 2)}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
