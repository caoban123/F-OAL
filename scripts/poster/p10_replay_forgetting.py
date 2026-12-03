"""P10 (strength 2): forgetting of two replay methods, ER and DER++, in the P2 harness.

Both keep a reservoir buffer of 5,000 cached features and train a linear head with AdamW on
the stream batch plus buffer samples. F-OAL is rerun on the same machine only as a timing
and consistency reference (its forgetting must equal P2). Plan: results/poster/p10_replay_forgetting/PLAN.md.

Usage:
    python scripts/poster/p10_replay_forgetting.py --features <feature dir> \
        --out results/poster/p10_replay_forgetting
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.baselines.er import ERAgent  # noqa: E402
from src.foal.poster.stream import FOALHead, build_stream, load_split, make_runner  # noqa: E402
from src.foal.poster.tracking import log_run  # noqa: E402

SEEDS = (42, 123, 2026)
BUFFER = 5000


class ERHead:
    """ER (``src/foal/baselines/er.py``, unchanged) behind the harness ``Head`` interface."""

    def __init__(self, seed: int, buffer: int = BUFFER):
        torch.manual_seed(seed)
        self.agent = ERAgent(feature_dim=768, initial_classes=1, buffer_capacity=buffer, seed=seed)

    def start_task(self, total_classes: int, task_id: int) -> None:
        if task_id == 0:
            self.agent.model.expand_classes(total_classes)
            self.agent.num_classes = total_classes
            self.agent._init_optimizer()
        else:
            self.agent.before_task(task_id, total_classes)

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.agent.train_batch(x, y)

    def end_task(self) -> None:
        pass

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        self.agent.model.eval()
        with torch.no_grad():
            return self.agent.model(x)


class DERppHead(ERHead):
    """DER++ (Buzzega et al. 2020): ER plus distillation on logits stored with each buffer sample.

    Loss = CE(stream) + alpha * MSE(logits of buffer batch 1, stored logits)
    + beta * CE(buffer batch 2). Stored logits cover the classes that existed when the
    sample entered the buffer; the MSE uses those columns only.
    """

    def __init__(self, seed: int, buffer: int = BUFFER, alpha: float = 0.1, beta: float = 0.5):
        super().__init__(seed, buffer)
        self.alpha, self.beta, self.capacity = alpha, beta, buffer
        self.rng = random.Random(seed)
        self.feats: list[torch.Tensor] = []
        self.labels: list[int] = []
        self.logits: list[torch.Tensor] = []
        self.seen = 0

    def _add(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
        for xi, yi, zi in zip(x, y, z):
            if len(self.labels) < self.capacity:
                self.feats.append(xi.clone())
                self.labels.append(int(yi))
                self.logits.append(zi.clone())
            else:
                j = self.rng.randint(0, self.seen)
                if j < self.capacity:
                    self.feats[j], self.labels[j], self.logits[j] = xi.clone(), int(yi), zi.clone()
            self.seen += 1

    def _sample(self, k: int) -> list[int]:
        return self.rng.sample(range(len(self.labels)), min(k, len(self.labels)))

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        model, opt = self.agent.model, self.agent.optimizer
        model.train()
        opt.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        if self.labels:
            idx = self._sample(len(y))
            xb = torch.stack([self.feats[i] for i in idx])
            zb = model(xb)
            mse = torch.stack([F.mse_loss(zb[r, :len(self.logits[i])], self.logits[i])
                               for r, i in enumerate(idx)]).mean()
            idx2 = self._sample(len(y))
            xb2 = torch.stack([self.feats[i] for i in idx2])
            yb2 = torch.tensor([self.labels[i] for i in idx2])
            loss = loss + self.alpha * mse + self.beta * F.cross_entropy(model(xb2), yb2)
        loss.backward()
        opt.step()
        self._add(x, y, out.detach())


def make_head(name: str, seed: int):
    if name == 'er':
        return ERHead(seed)
    if name == 'derpp':
        return DERppHead(seed)
    if name == 'foal':
        return FOALHead(projection=True, dim=1000, seed=seed, gamma=1.0)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--features', required=True)
    parser.add_argument('--out', default='results/poster/p10_replay_forgetting')
    parser.add_argument('--datasets', default='cifar100,dtd')
    parser.add_argument('--heads', default='foal,er,derpp')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'runs.csv'
    rows: list[dict] = []
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding='utf-8')))
    done = {(r['dataset'], r['head'], str(r['seed'])) for r in rows}

    for dataset in args.datasets.split(','):
        train = load_split(args.features, dataset, 'train')
        test = load_split(args.features, dataset, 'test')
        run = make_runner(train, test, fusion=True)
        for seed in SEEDS:
            stream = build_stream(dataset, seed, train.labels.numpy(), test.labels.numpy())
            for name in args.heads.split(','):
                if (dataset, name, str(seed)) in done:
                    continue
                t0 = time.monotonic()
                m = run(make_head(name, seed), stream)
                row = {'dataset': dataset, 'head': name, 'seed': seed,
                       'a_avg': round(100 * m['average_incremental_accuracy'], 4),
                       'a_last': round(100 * m['last_accuracy'], 4),
                       'forgetting': round(100 * m['forgetting_past_tasks'], 4),
                       'seconds': round(time.monotonic() - t0, 1)}
                rows.append(row)
                print(json.dumps(row), flush=True)
                if not args.no_wandb:
                    log_run(f'p10_{name}_{dataset}_seed{seed}', 'P10_replay_forgetting',
                            {'dataset': dataset, 'head': name, 'seed': seed, 'buffer': BUFFER if name != 'foal' else 0,
                             'backbone': 'augreg2_in21k_ft_in1k', 'features': 'ff',
                             'derpp_alpha': 0.1, 'derpp_beta': 0.5, 'optimizer': 'AdamW lr 1e-3 wd 1e-4'},
                            {'a_avg_pct': row['a_avg'], 'a_last_pct': row['a_last'],
                             'forgetting_pct': row['forgetting'], 'seconds': row['seconds']},
                            m['task_matrix'], (dataset, name))
                with csv_path.open('w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

    summary = {}
    for r in rows:
        summary.setdefault(f"{r['dataset']}/{r['head']}", []).append(r)
    agg = {k: {f'{m}_mean': statistics.mean(float(r[m]) for r in v) for m in ('a_avg', 'a_last', 'forgetting', 'seconds')}
           for k, v in summary.items()}
    for k, v in summary.items():
        agg[k]['forgetting_std'] = statistics.stdev(float(r['forgetting']) for r in v) if len(v) > 1 else 0.0
    (out / 'summary.json').write_text(json.dumps(agg, indent=2), encoding='utf-8')
    print(json.dumps(agg, indent=1))


if __name__ == '__main__':
    main()
