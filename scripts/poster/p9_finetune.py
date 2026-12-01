"""P9: fine-tune the ViT, either on all training images (ceiling) or on task 1 only (direction 2).

Recipe fixed in ``results/poster/p9_frozen_ceiling/PLAN.md`` and identical for every run:
full fine-tune of ``vit_base_patch16_224.augreg2_in21k_ft_in1k`` with one linear layer on
the F-OAL feature (LayerNorm of the mean of the 12 block CLS tokens); AdamW lr 3e-5, weight
decay 0.05, batch 64, 5 epochs, cosine decay with 5 % linear warm-up, fp16 autocast, label
smoothing 0.1; train images RandomResizedCrop(224, scale 0.6-1) + horizontal flip, raw [0, 1]
input like the A0 protocol. The model after the last epoch is kept (no epoch selection).

* ``--scope all``: joint, offline fine-tune on every training image (the ceiling, arm C).
  Saves the test predictions so the ceiling can be scored on each seed's task partition.
* ``--scope task1 --seed S``: only the training images of task 1 of the stream with class
  order seed S (arm B). Saves the adapted backbone for ``extract_features.py --checkpoint``.

A checkpoint is written after every epoch (overwritten), so a stopped kernel loses at most
one epoch.

Usage:
    python scripts/poster/p9_finetune.py --dataset imagenet_r --scope all --out out/p9
    python scripts/poster/p9_finetune.py --dataset cifar100 --scope task1 --seed 42 --out out/p9
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.poster.extract_features import load_sources  # noqa: E402
from src.foal.datasets import cifar100_transforms  # noqa: E402
from src.foal.poster.stream import build_stream  # noqa: E402

BACKBONE = 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
RECIPE = {'optimizer': 'AdamW', 'lr': 3e-5, 'weight_decay': 0.05, 'batch_size': 64, 'epochs': 5,
          'warmup_fraction': 0.05, 'schedule': 'cosine', 'label_smoothing': 0.1, 'amp': 'fp16',
          'train_aug': 'RandomResizedCrop(224, scale=(0.6, 1)) + HorizontalFlip', 'input': 'raw [0, 1]'}


class Images(Dataset):
    """Selected samples of a source as (image tensor, target)."""

    def __init__(self, source, ids: list[int], targets: list[int], transform):
        self.source, self.ids, self.targets, self.transform = source, ids, targets, transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        return self.transform(self.source[self.ids[i]]['img'].convert('RGB')), self.targets[i]


class FFClassifier(nn.Module):
    """ViT whose output is the F-OAL feature (norm of the mean block CLS) and a linear layer."""

    def __init__(self, num_classes: int):
        super().__init__()
        import timm
        self.vit = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
        self.fc = nn.Linear(self.vit.embed_dim, num_classes)
        self._cls: list[torch.Tensor] = []
        for block in self.vit.blocks:
            block.register_forward_hook(lambda _m, _i, out: self._cls.append(out[:, 0, :]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._cls = []
        self.vit.forward_features(x)
        return self.fc(self.vit.norm(torch.stack(self._cls).mean(dim=0)))


def labels_of(source) -> list[int]:
    """Integer labels of a source without decoding images."""
    return [int(v) for v in source['fine_label']] if not hasattr(source, 'rows') else list(source.fine_label)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> torch.Tensor:
    """Arg-max predictions over a loader, in loader order."""
    model.eval()
    out = []
    for images, _ in loader:
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
            out.append(model(images.to(device, non_blocking=True)).argmax(1).cpu())
    return torch.cat(out)


def main() -> None:
    """Fine-tune once with the fixed recipe and save what the P9 analysis needs."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dataset', required=True, choices=['cifar100', 'imagenet_r'])
    parser.add_argument('--scope', required=True, choices=['all', 'task1'])
    parser.add_argument('--seed', type=int, default=0, help='Class-order seed (task1) / init seed')
    parser.add_argument('--out', default='out/p9')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=None, help='Smoke tests only')
    parser.add_argument('--epochs', type=int, default=RECIPE['epochs'], help='Smoke tests only')
    parser.add_argument('--max-steps', type=int, default=None, help='Smoke tests only: stop each epoch early')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_src, test_src = load_sources(args.dataset, args.limit)
    if args.limit and args.dataset != 'imagenet_r':
        train_src, test_src = (s.select(range(min(args.limit, len(s)))) for s in (train_src, test_src))
    y_train, y_test = labels_of(train_src), labels_of(test_src)

    if args.scope == 'all':
        ids, targets, n_classes = list(range(len(y_train))), y_train, max(y_train + y_test) + 1
        name = f'ceiling_{args.dataset}'
    else:
        stream = build_stream(args.dataset, args.seed, np.asarray(y_train), np.asarray(y_test))
        spec = stream.specs[0]
        ids = list(spec.train_indices)
        targets = [stream.mapping[y_train[i]] for i in ids]
        n_classes = spec.total_seen_classes
        name = f'adapt_{args.dataset}_seed{args.seed}'

    from torchvision import transforms
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                                   transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    test_tf = cifar100_transforms(size=224, interpolation='bilinear', normalize=False)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(Images(train_src, ids, targets, train_tf), batch_size=RECIPE['batch_size'],
                              shuffle=True, generator=gen, num_workers=args.num_workers, drop_last=False,
                              pin_memory=device == 'cuda', persistent_workers=args.num_workers > 0)
    model = FFClassifier(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE['lr'], weight_decay=RECIPE['weight_decay'])
    total = args.epochs * len(train_loader)
    warm = max(1, int(RECIPE['warmup_fraction'] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    loss_fn = nn.CrossEntropyLoss(label_smoothing=RECIPE['label_smoothing'])
    log = {'name': name, 'dataset': args.dataset, 'scope': args.scope, 'seed': args.seed,
           'num_train_images': len(ids), 'num_classes': n_classes, 'recipe': {**RECIPE, 'epochs': args.epochs},
           'backbone': BACKBONE, 'device': device, 'epochs': []}
    t0 = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        seen, loss_sum = 0, 0.0
        for step, (images, y) in enumerate(train_loader):
            images, y = images.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                loss = loss_fn(model(images), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen += len(y)
            loss_sum += loss.item() * len(y)
            if step % 100 == 0:
                print(f'{name} epoch {epoch} step {step}/{len(train_loader)} loss {float(loss):.3f}', flush=True)
            if args.max_steps and step + 1 >= args.max_steps:
                break
        entry = {'epoch': epoch, 'train_loss': loss_sum / seen, 'minutes': round((time.monotonic() - t0) / 60, 1)}
        log['epochs'].append(entry)
        torch.save({k: v.half() for k, v in model.vit.state_dict().items()}, out / f'{name}_backbone.pt')
        print(json.dumps(entry), flush=True)

    if args.scope == 'all':
        test_loader = DataLoader(Images(test_src, list(range(len(y_test))), y_test, test_tf), batch_size=128,
                                 shuffle=False, num_workers=args.num_workers)
        pred = predict(model, test_loader, device)
        log['test_accuracy_pct'] = 100 * float((pred == torch.tensor(y_test)).float().mean())
        torch.save({'pred': pred, 'labels': torch.tensor(y_test)}, out / f'{name}_test_pred.pt')
        print('test accuracy', log['test_accuracy_pct'], flush=True)
    (out / f'{name}.json').write_text(json.dumps(log, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
