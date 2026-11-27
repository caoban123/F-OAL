"""P0 acceptance: recompute A0 (full F-OAL) from cached features and compare to the reproduction.

The cache is accepted only if every (dataset, seed) A0 run recomputed on CPU from the
cached features matches the numbers already reported by the team (README / W&B):

* CIFAR-100: ``results/cifar100_multiseed/analysis/multiseed_summary_table.csv``
* DTD: ``results/dtd/{dtd_a0_full, a0_seed123, a0_seed2026}/metrics.json``
* FGVC-Aircraft: ``results/aircraft_ablation/aircraft_a0_full_seed*/metrics.json``

Tolerance: 0.05 percentage points on A_avg and A_last (GPU vs CPU float noise).
It also runs C3-E (DTD, LANCZOS raw resize) next to the reported C3-D (bilinear raw).

Usage:
    python scripts/poster/p0_feature_cache_check.py --features features --out results/poster/p0_feature_cache_check
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.stream import FOALHead, build_stream, load_split, make_runner  # noqa: E402

SEEDS = (42, 123, 2026)
TOL_PP = 0.05


def reference_numbers() -> dict[tuple[str, int], tuple[float, float]]:
    """Read the reported A0 (A_avg %, A_last %) of each dataset and seed from ``results/``."""
    ref: dict[tuple[str, int], tuple[float, float]] = {}
    table = ROOT / 'results/cifar100_multiseed/analysis/multiseed_summary_table.csv'
    rows = {(r['metric'], r['configuration']): r for r in csv.DictReader(table.open(encoding='utf-8'))}
    avg = rows[('average_incremental_accuracy_pct', 'Full F-OAL')]
    last = rows[('last_accuracy_pct', 'Full F-OAL')]
    for s in SEEDS:
        ref[('cifar100', s)] = (float(avg[f'seed_{s}']), float(last[f'seed_{s}']))
    dtd_dirs = {42: 'dtd/dtd_a0_full', 123: 'dtd/a0_seed123', 2026: 'dtd/a0_seed2026'}
    for dataset, dirs in (('dtd', dtd_dirs),
                          ('aircraft', {s: f'aircraft_ablation/aircraft_a0_full_seed{s}' for s in SEEDS})):
        for s, d in dirs.items():
            m = json.loads((ROOT / 'results' / d / 'metrics.json').read_text(encoding='utf-8'))
            ref[(dataset, s)] = (100 * m['average_incremental_accuracy'], 100 * m['last_accuracy'])
    return ref


def run_a0(feature_dir: str, dataset: str, seed: int, interpolation: str | None = None) -> dict:
    """Full F-OAL (FF + SP, D=1000, gamma=1, official uniform P) on one seeded stream."""
    train = load_split(feature_dir, dataset, 'train', interpolation)
    test = load_split(feature_dir, dataset, 'test', interpolation)
    stream = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
    run = make_runner(train, test, fusion=True)
    return run(FOALHead(projection=True, dim=1000, seed=seed, gamma=1.0), stream)


def main() -> None:
    """Recompute A0 for 3 datasets x 3 seeds, compare, run C3-E, write csv/json."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p0_feature_cache_check')
    parser.add_argument('--datasets', default='dtd,aircraft,cifar100')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = reference_numbers()
    rows, ok = [], True
    for dataset in args.datasets.split(','):
        for seed in SEEDS:
            m = run_a0(args.features, dataset, seed)
            a, l = 100 * m['average_incremental_accuracy'], 100 * m['last_accuracy']
            ra, rl = ref[(dataset, seed)]
            match = abs(a - ra) <= TOL_PP and abs(l - rl) <= TOL_PP
            ok &= match
            rows.append({'dataset': dataset, 'seed': seed, 'a_avg': round(a, 4), 'a_last': round(l, 4),
                         'ref_a_avg': round(ra, 4), 'ref_a_last': round(rl, 4),
                         'diff_a_avg': round(a - ra, 4), 'diff_a_last': round(l - rl, 4), 'match': match})
            print(json.dumps(rows[-1]), flush=True)

    c3e = []
    for seed in (SEEDS if 'dtd' in args.datasets else ()):
        m = run_a0(args.features, 'dtd', seed, interpolation='lanczos')
        c3e.append({'condition': 'C3-E lanczos raw', 'seed': seed,
                     'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                     'a_last': round(100 * m['last_accuracy'], 4),
                     'forgetting_past_tasks': round(100 * m['forgetting_past_tasks'], 4)})
        print(json.dumps(c3e[-1]), flush=True)

    with (out / 'a0_check.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if c3e:
        with (out / 'c3e_dtd_lanczos.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(c3e[0]))
            w.writeheader()
            w.writerows(c3e)
    (out / 'summary.json').write_text(json.dumps({'accepted': ok, 'tolerance_pp': TOL_PP,
                                                     'a0': rows, 'c3e': c3e}, indent=2), encoding='utf-8')
    print('P0 ACCEPTED' if ok else 'P0 REJECTED: cache does not reproduce the reported A0')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
