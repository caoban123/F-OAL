"""P1 (strength S1): one-pass block RLS equals one-shot ridge regression on all data seen.

After the full class-incremental stream, the RLS weights ``W_RLS`` are compared with the
closed-form ridge solution ``W = (Z^T Z + gamma I)^-1 Z^T Y`` computed at once on every
training sample of the stream (float64). Acceptance: relative Frobenius difference
<= 1e-8 and identical test predictions.

Usage:
    python scripts/poster/p1_rls_equals_ridge.py --features features --out results/poster/p1_rls_equals_ridge
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.stream import FOALHead, build_stream, load_split, make_runner  # noqa: E402


def compare(feature_dir: str, dataset: str, seed: int = 42, gamma: float = 1.0) -> dict:
    """Run the RLS stream, solve ridge once on the same data, and compare weights/predictions."""
    train = load_split(feature_dir, dataset, 'train')
    test = load_split(feature_dir, dataset, 'test')
    stream = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
    head = FOALHead(projection=True, dim=1000, seed=seed, gamma=gamma, projection_float64=True)
    metrics = make_runner(train, test, fusion=True)(head, stream)

    ids = [i for spec in stream.specs for i in spec.train_indices]
    z = head.transform(train.ff[ids]).double()
    y = torch.nn.functional.one_hot(stream.mapped(train.labels[ids]), len(stream.order)).double()
    w_ridge = torch.linalg.solve(z.T @ z + gamma * torch.eye(z.shape[1], dtype=torch.float64), z.T @ y)
    w_rls = head.rls.W
    rel = float(torch.linalg.norm(w_rls - w_ridge) / torch.linalg.norm(w_ridge))

    test_ids = [i for spec in stream.specs for i in stream.task_test_ids(spec)]
    zt = head.transform(test.ff[test_ids]).double()
    pred_rls = (zt @ w_rls).argmax(1)
    pred_ridge = (zt @ w_ridge).argmax(1)
    agree = float((pred_rls == pred_ridge).double().mean())
    return {'dataset': dataset, 'seed': seed, 'gamma': gamma, 'train_samples': len(ids),
            'relative_frobenius_diff': rel, 'max_abs_diff': float((w_rls - w_ridge).abs().max()),
            'test_prediction_agreement': agree, 'a_last_rls_pct': 100 * metrics['last_accuracy'],
            'accepted': rel <= 1e-8 and agree == 1.0}


def main() -> None:
    """Run P1 on CIFAR-100 and FGVC-Aircraft and write ``results.json``."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', default='features')
    parser.add_argument('--out', default='results/poster/p1_rls_equals_ridge')
    parser.add_argument('--datasets', default='aircraft,cifar100')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [compare(args.features, d) for d in args.datasets.split(',')]
    for r in rows:
        print(json.dumps(r))
    (out / 'results.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    sys.exit(0 if all(r['accepted'] for r in rows) else 1)


if __name__ == '__main__':
    main()
