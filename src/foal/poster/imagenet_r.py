"""ImageNet-R for the poster experiment P9 (data far from the ViT pre-training images).

ImageNet-R (Hendrycks et al., 2021) holds 30,000 renditions (art, cartoons, sketches,
toys...) of 200 ImageNet classes and has no official train/test split. As fixed in
``results/poster/p9_frozen_ceiling/PLAN.md``: labels are the sorted ``wnid`` values and the
split is a stratified 80/20 split per class drawn with seed 0.

Both splits expose the ``{'img', 'fine_label'}`` samples of the other loaders, so
``scripts/poster/extract_features.py`` and the fine-tuning script use them unchanged.
"""
from __future__ import annotations

import numpy as np

HF_ID = 'axiong/imagenet-r'
SPLIT_SEED = 0
TRAIN_FRACTION = 0.8


class _Rows:
    """Read-only view of selected rows of the Hugging Face dataset."""

    def __init__(self, data, rows: list[int], labels: list[int]):
        self.data = data
        self.rows = rows
        self.fine_label = labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return {'img': self.data[self.rows[index]]['image'], 'fine_label': self.fine_label[index]}


def split_rows(wnids: list[str], seed: int = SPLIT_SEED) -> tuple[list[int], list[int], list[str]]:
    """Stratified per-class split of row ids.

    Returns:
        ``(train_rows, test_rows, classes)`` with ``classes`` the sorted wnids (label = position).
    """
    classes = sorted(set(wnids))
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[int]] = {c: [] for c in classes}
    for row, w in enumerate(wnids):
        by_class[w].append(row)
    train, test = [], []
    for c in classes:
        rows = rng.permutation(by_class[c]).tolist()
        cut = int(round(TRAIN_FRACTION * len(rows)))
        train += sorted(rows[:cut])
        test += sorted(rows[cut:])
    return sorted(train), sorted(test), classes


def load_imagenet_r(limit: int | None = None):
    """Return ``(train, test)`` sources of ImageNet-R.

    Args:
        limit: Smoke tests only: stream the first ``limit`` images instead of downloading all.
    """
    from datasets import load_dataset
    if limit:
        data = list(load_dataset(HF_ID, split='test', streaming=True).take(limit))
        wnids = [r['wnid'] for r in data]
    else:
        data = load_dataset(HF_ID, split='test')
        wnids = list(data['wnid'])
    train_rows, test_rows, classes = split_rows(wnids)
    label = {c: i for i, c in enumerate(classes)}
    make = lambda rows: _Rows(data, rows, [label[wnids[r]] for r in rows])  # noqa: E731
    train, test = make(train_rows), make(test_rows)
    train.classes = test.classes = classes
    train.rows_in_source, test.rows_in_source = train_rows, test_rows
    return train, test
