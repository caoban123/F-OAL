"""Class-incremental streams over cached features, identical to ``scripts/train.py``.

``scripts/train.py`` extracts ViT features task by task; the poster experiments reuse
features cached once per sample (``scripts/poster/extract_features.py``) and rebuild
the very same class order, task split, batch order and evaluation, so the A0 numbers
of the reproduction can be recomputed on CPU and every head is compared on the same
stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.foal.datasets import make_class_order, make_task_specs
from src.foal.dtd_datasets import make_dtd_class_order, make_dtd_task_specs
from src.foal.metrics import summary_from_task_matrix
from src.foal.projection import SmoothProjection
from src.foal.rls import OnlineRidgeRLS

DEFAULT_BACKBONE_TAG = 'augreg2_in21k_ft_in1k'
#: A0 preprocessing of each dataset in the reproduction (configs/*a0*).
A0_INTERPOLATION = {'cifar100': 'bilinear', 'dtd': 'bilinear', 'aircraft': 'lanczos', 'imagenet_r': 'bilinear'}


@dataclass
class Split:
    """Cached features of one split: ``ff``/``last`` [N, 768] float32 and ``labels`` [N]."""

    ff: torch.Tensor
    last: torch.Tensor
    labels: torch.Tensor
    blocks: torch.Tensor | None = None

    def features(self, fusion: bool) -> torch.Tensor:
        """Return the FF feature (mean of 12 CLS + LayerNorm) or the last-block feature."""
        return self.ff if fusion else self.last


def load_split(feature_dir: str | Path, dataset: str, split: str, interpolation: str | None = None,
               backbone_tag: str = DEFAULT_BACKBONE_TAG, normalize: bool = False) -> Split:
    """Load one cached split written by ``extract_features.py``.

    Args:
        feature_dir: Directory holding the ``.pt`` files.
        dataset: ``cifar100``, ``aircraft`` or ``dtd``.
        split: ``train`` or ``test``.
        interpolation: Resize interpolation; defaults to the A0 one of the dataset.
        backbone_tag: Pretrained tag of the backbone (part of the file name).
        normalize: Whether the cached images were normalized.

    Returns:
        The cached ``Split``.
    """
    interpolation = interpolation or A0_INTERPOLATION[dataset]
    name = f'{dataset}_{interpolation}_{"norm" if normalize else "raw"}_{backbone_tag}_{split}.pt'
    saved = torch.load(Path(feature_dir) / name, map_location='cpu', weights_only=False)
    return Split(ff=saved['ff'], last=saved['last'], labels=saved['labels'].long(),
                 blocks=saved.get('blocks'))


@dataclass
class Stream:
    """Class order, task specs and label mapping of one seeded class-incremental stream."""

    dataset: str
    seed: int
    order: list[int]
    specs: list
    mapping: dict[int, int]
    test_labels: np.ndarray

    def task_test_ids(self, spec) -> list[int]:
        """Test indices of the classes introduced by ``spec`` (same rule as train.py)."""
        new = set(spec.new_original_labels)
        return [i for i in spec.seen_test_indices if int(self.test_labels[i]) in new]

    def mapped(self, labels: torch.Tensor) -> torch.Tensor:
        """Map original labels to incremental class indices."""
        return torch.tensor([self.mapping[int(v)] for v in labels], dtype=torch.long)


def build_stream(dataset: str, seed: int, train_labels, test_labels) -> Stream:
    """Rebuild the stream of ``scripts/train.py`` for one seed (class order seed = seed).

    CIFAR-100 and FGVC-Aircraft: 100 classes in 10 tasks of 10. DTD: 40 of 47 classes in
    10 tasks of 4, 40 training images per class drawn with the same seed. ImageNet-R (P9):
    200 classes in 10 tasks of 20.
    """
    train = np.asarray(train_labels)
    test = np.asarray(test_labels)
    if dataset == 'dtd':
        order = make_dtd_class_order(num_classes_to_use=40, total_classes=47, seed=seed)
        specs = make_dtd_task_specs(train, test, order, 4, samples_per_class=40, seed=seed)
    elif dataset == 'imagenet_r':
        order = make_class_order(200, seed)
        specs = make_task_specs(train, test, order, 20)
    else:
        order = make_class_order(100, seed)
        specs = make_task_specs(train, test, order, 10)
    return Stream(dataset, seed, order, specs, {o: i for i, o in enumerate(order)}, test)


class Head(Protocol):
    """Interface of a class-incremental classifier trained on cached features."""

    def start_task(self, total_classes: int, task_id: int) -> None: ...
    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None: ...
    def end_task(self) -> None: ...
    def scores(self, x: torch.Tensor) -> torch.Tensor: ...


def run_stream(head: Head, stream: Stream, train: torch.Tensor, train_labels: torch.Tensor,
               test: torch.Tensor, batch_size: int = 10, stream_seed: int | None = None,
               eval_batch: int = 4096) -> dict:
    """Train ``head`` one pass over the stream and evaluate on all seen tasks after each task.

    Batches follow train.py exactly: ``DataLoader(shuffle=True)`` with a generator seeded
    ``stream_seed + task_id``. Evaluation is top-1 accuracy per seen task.

    Args:
        head: Classifier implementing ``Head``.
        stream: Stream from ``build_stream``.
        train: Train feature matrix indexed by sample id.
        train_labels: Original train labels indexed by sample id.
        test: Test feature matrix indexed by sample id.
        batch_size: Online mini-batch size (10 in the paper).
        stream_seed: Seed of batch shuffling (defaults to ``stream.seed``).
        eval_batch: Rows scored at once during evaluation.

    Returns:
        ``summary_from_task_matrix`` metrics plus ``task_matrix``.
    """
    stream_seed = stream.seed if stream_seed is None else stream_seed
    matrix: list[list[float]] = []
    test_sets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, spec in enumerate(stream.specs):
        head.start_task(spec.total_seen_classes, spec.task_id)
        ids = list(spec.train_indices)
        x_task = train[ids]
        y_task = stream.mapped(train_labels[ids])
        gen = torch.Generator().manual_seed(stream_seed + spec.task_id)
        loader = DataLoader(TensorDataset(x_task, y_task), batch_size=batch_size, shuffle=True,
                            generator=gen, drop_last=False, num_workers=0)
        for xb, yb in loader:
            head.fit_batch(xb, yb)
        head.end_task()
        row = []
        for prev in stream.specs[:k + 1]:
            if prev.task_id not in test_sets:
                tid = stream.task_test_ids(prev)
                test_sets[prev.task_id] = (test[tid], stream.mapped(torch.as_tensor(stream.test_labels[tid])))
            xt, yt = test_sets[prev.task_id]
            correct = 0
            for s in range(0, len(yt), eval_batch):
                correct += int((head.scores(xt[s:s + eval_batch]).argmax(1).cpu() == yt[s:s + eval_batch]).sum())
            row.append(correct / len(yt))
        matrix.append(row)
    return {'task_matrix': matrix, **summary_from_task_matrix(matrix)}


class FOALHead:
    """F-OAL head: optional SmoothProjection (sigmoid of a fixed random map) + block RLS.

    Mirrors ``FOALModel`` with cached encoder outputs: projection in float32, RLS in
    float64, gamma-regularized ridge solution updated by the Woodbury identity.
    """

    def __init__(self, feature_dim: int = 768, projection: bool = True, dim: int = 1000,
                 seed: int = 42, gamma: float = 1.0, init: str = 'official_uniform',
                 projection_float64: bool = False):
        self.projection_float64 = projection_float64
        self.projection = SmoothProjection(feature_dim, dim, seed=seed, initialization=init) \
            if projection else None
        self.rls = OnlineRidgeRLS(dim if projection else feature_dim, gamma=gamma)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frozen SmoothProjection (identity without SP).

        By default in float32 like ``FOALModel``; ``projection_float64`` makes the map
        independent of the batch shape (used by P1 to compare RLS and ridge on identical rows).
        """
        with torch.no_grad():
            if self.projection is None:
                return x.double() if self.projection_float64 else x
            if self.projection_float64:
                return torch.sigmoid(x.double() @ self.projection.weight.double())
            return self.projection(x)

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Add output columns for the classes of the new task."""
        self.rls.expand_classes(total_classes)

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """One Woodbury RLS update on a mini-batch."""
        self.rls.update(self.transform(x), y)

    def end_task(self) -> None:
        """Nothing to finalize: RLS is always the current ridge solution."""

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Linear scores of the current ridge classifier."""
        return self.rls.scores(self.transform(x))


def make_runner(train_split: Split, test_split: Split, fusion: bool = True) -> Callable:
    """Return ``run(head, stream)`` bound to one dataset's cached features."""
    train = train_split.features(fusion)
    test = test_split.features(fusion)

    def run(head: Head, stream: Stream, **kwargs) -> dict:
        """Run ``head`` on ``stream`` with the bound features."""
        return run_stream(head, stream, train, train_split.labels, test, **kwargs)

    return run
