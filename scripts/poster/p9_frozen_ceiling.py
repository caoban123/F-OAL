"""P9 analysis: what the frozen backbone costs, near (CIFAR-100) vs far (ImageNet-R).

Reads the features written by ``extract_features.py`` (frozen ViT and, per seed, the ViT
adapted on task 1) and the test predictions of the joint fine-tune (``p9_finetune.py
--scope all``), then for each dataset and class-order seed:

* arm A: F-OAL (P2 head: FF, D = 1000, gamma = 1) on frozen features -> A_last, A_avg;
* arm B: the same F-OAL on the task-1-adapted features (direction 2);
* arm C: the ceiling, scored on the seed's task partition like A_last (mean over tasks of
  per-task accuracy), so ``gap = C - A_last(A)`` is paired per seed.

Rules fixed in ``results/poster/p9_frozen_ceiling/PLAN.md`` before running: gate CIFAR-100
A_last(A) = 85.71 +- 0.3; weakness 2 stands if mean gap_ImageNet-R - gap_CIFAR >= 5 and
gap_ImageNet-R >= 5; direction 2 helps if A_last(B) - A_last(A) >= 2 on ImageNet-R.

Usage:
    python scripts/poster/p9_frozen_ceiling.py --features features --p9 out/p9 \
        --out results/poster/p9_frozen_ceiling
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.poster.p2_head_swap import make_head  # noqa: E402
from src.foal.poster.stream import DEFAULT_BACKBONE_TAG, build_stream, load_split, make_runner  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)
GATE_CIFAR_A_LAST = 85.71
GATE_TOL = 0.3


def ceiling_on_partition(pred: torch.Tensor, labels: torch.Tensor, stream) -> float:
    """Mean over the stream's tasks of the per-task test accuracy of the fine-tuned model."""
    accs = []
    for spec in stream.specs:
        tid = torch.as_tensor(stream.task_test_ids(spec))
        accs.append(float((pred[tid] == labels[tid]).float().mean()))
    return 100 * sum(accs) / len(accs)


def main() -> None:
    """Score every arm and seed, apply the pre-registered rules, log offline W&B runs."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--p9', default='out/p9', help='Directory with ceiling_<dataset>_test_pred.pt')
    parser.add_argument('--out', default='results/poster/p9_frozen_ceiling')
    parser.add_argument('--datasets', default='cifar100,imagenet_r')
    parser.add_argument('--no-adapt', action='store_true', help='Skip arm B')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in args.datasets.split(','):
        test_frozen = load_split(args.features, ds, 'test')
        ceil = torch.load(Path(args.p9) / f'ceiling_{ds}_test_pred.pt', map_location='cpu')
        if not torch.equal(ceil['labels'].long(), test_frozen.labels):
            raise RuntimeError(f'{ds}: ceiling test labels do not follow the feature test order')
        train_frozen = load_split(args.features, ds, 'train')
        run_frozen = make_runner(train_frozen, test_frozen)
        for seed in SEEDS:
            stream = build_stream(ds, seed, train_frozen.labels.numpy(), test_frozen.labels.numpy())
            arms = {'A_frozen': run_frozen}
            if not args.no_adapt:
                tag = f'{DEFAULT_BACKBONE_TAG}_adapt_seed{seed}'
                arms['B_adapt_task1'] = make_runner(load_split(args.features, ds, 'train', backbone_tag=tag),
                                                    load_split(args.features, ds, 'test', backbone_tag=tag))
            row = {'dataset': ds, 'seed': seed,
                   'C_ceiling_a_last': round(ceiling_on_partition(ceil['pred'].long(), ceil['labels'].long(), stream), 4)}
            for arm, runner in arms.items():
                res = runner(make_head('foal', seed, 'cpu'), stream)
                row[f'{arm}_a_last'] = round(100 * res['last_accuracy'], 4)
                row[f'{arm}_a_avg'] = round(100 * res['average_incremental_accuracy'], 4)
                if not args.no_wandb:
                    log_run(f'p9_{arm}_{ds}_seed{seed}', 'P9_frozen_ceiling',
                            {'dataset': ds, 'arm': arm, 'seed': seed, 'head': 'foal', 'gamma': 1.0, 'D': 1000},
                            {'a_last': row[f'{arm}_a_last'], 'a_avg': row[f'{arm}_a_avg'],
                             'ceiling_a_last_same_partition': row['C_ceiling_a_last']},
                            res['task_matrix'], (ds, arm))
            row['gap_ceiling_minus_A'] = round(row['C_ceiling_a_last'] - row['A_frozen_a_last'], 4)
            if 'B_adapt_task1_a_last' in row:
                row['gain_B_minus_A'] = round(row['B_adapt_task1_a_last'] - row['A_frozen_a_last'], 4)
            rows.append(row)
            print(json.dumps(row), flush=True)
        ft_log = Path(args.p9) / f'ceiling_{ds}.json'
        if not args.no_wandb and ft_log.exists():
            ft = json.loads(ft_log.read_text(encoding='utf-8'))
            log_run(f'p9_C_ceiling_{ds}', 'P9_frozen_ceiling', {'dataset': ds, 'arm': 'C_ceiling', **ft['recipe']},
                    {'test_accuracy_pct': ft['test_accuracy_pct'],
                     'ceiling_a_last_mean_over_seeds': statistics.mean(r['C_ceiling_a_last'] for r in rows if r['dataset'] == ds)},
                    None, (ds, 'C_ceiling'))

    with (out / 'runs.csv').open('w', newline='', encoding='utf-8') as f:
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('dataset', 'seed'), k))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k not in ('dataset', 'seed')]
    per = {ds: {k: statistics.mean(r[k] for r in rows if r['dataset'] == ds and k in r) for k in keys
                if any(k in r for r in rows if r['dataset'] == ds)}
           for ds in args.datasets.split(',')}
    summary: dict = {'per_dataset': per}
    if 'cifar100' in per:
        summary['gate'] = {'cifar100_A_last': per['cifar100']['A_frozen_a_last'], 'target': GATE_CIFAR_A_LAST,
                           'passed': abs(per['cifar100']['A_frozen_a_last'] - GATE_CIFAR_A_LAST) <= GATE_TOL}
    if {'cifar100', 'imagenet_r'} <= per.keys():
        g_far, g_near = per['imagenet_r']['gap_ceiling_minus_A'], per['cifar100']['gap_ceiling_minus_A']
        summary['weakness2'] = {'gap_imagenet_r': g_far, 'gap_cifar100': g_near, 'difference': g_far - g_near,
                                'stands': bool(g_far - g_near >= 5 and g_far >= 5)}
    if 'imagenet_r' in per and 'gain_B_minus_A' in per['imagenet_r']:
        g = per['imagenet_r']['gain_B_minus_A']
        summary['direction2'] = {'gain_imagenet_r': g, 'helps': bool(g >= 2)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
