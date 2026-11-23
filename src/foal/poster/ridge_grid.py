"""Gamma x D sweeps of F-OAL computed in closed form (poster experiments E5, E5b, E9).

Because one-pass RLS equals ridge regression on all data seen (E1), the classifier after
task ``t`` is ``W_t(gamma) = (Z_t^T Z_t + gamma I)^-1 Z_t^T Y_t`` with ``Z = sigmoid(h P)``.
One eigendecomposition per task gives ``W_t`` for every gamma at once, so a full
gamma x D grid costs a few eigendecompositions instead of thousands of RLS passes.

When the task prefix has fewer samples than ``D`` the dual form is used
(``Z^T (Z Z^T + gamma I)^-1 Y``); both forms give the same ridge solution.

GCV (E9) picks gamma from quantities a stream can keep (``n``, ``sum ||Y||^2``,
``G = Z^T Z``, ``B = Z^T Y``):
``GCV(gamma) = n * RSS(gamma) / (n - df(gamma))^2`` with ``df = sum s_i / (s_i + gamma)``
(Golub, Heath & Wahba, 1979).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from src.foal.metrics import summary_from_task_matrix
from src.foal.projection import SmoothProjection
from src.foal.poster.stream import Stream

GAMMAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
DIMS = (250, 500, 1000, 2000, 5000, 10000)
GCV_GAMMAS = tuple(float(g) for g in np.logspace(-3, 3, 25))


def project(h: torch.Tensor, weight: torch.Tensor, device, chunk: int = 4096) -> torch.Tensor:
    """``sigmoid(h @ P)`` in float32 chunks (as FOALModel), returned in float64 on ``device``."""
    out = []
    for s in range(0, len(h), chunk):
        out.append(torch.sigmoid(h[s:s + chunk].to(device, weight.dtype) @ weight).double())
    return torch.cat(out)


@dataclass
class GridResult:
    """Task matrices per gamma for one (dataset, seed, D), plus the GCV-selected run."""

    dataset: str
    seed: int
    dim: int
    matrices: dict[float, list[list[float]]] = field(default_factory=dict)
    gcv_matrix: list[list[float]] = field(default_factory=list)
    gcv_gammas: list[float] = field(default_factory=list)

    def summary(self, gamma: float | None = None) -> dict:
        """Metrics for one grid gamma, or for the GCV run when ``gamma`` is None."""
        return summary_from_task_matrix(self.gcv_matrix if gamma is None else self.matrices[gamma])


def _accuracy_per_task(scores: torch.Tensor, labels: torch.Tensor, slices) -> list[float]:
    """Top-1 accuracy of each seen task's test block."""
    pred = scores.argmax(1).cpu()
    return [float((pred[a:b] == labels[a:b]).double().mean()) for a, b in slices]


def _gcv_pick(evals: torch.Tensor, proj_y: torch.Tensor, n: int, sum_y2: float, dual: bool) -> float:
    """Return the gamma in ``GCV_GAMMAS`` minimizing GCV for the current statistics."""
    best, best_val = GCV_GAMMAS[0], float('inf')
    s = evals.clamp_min(0)
    py2 = (proj_y ** 2).sum(1)  # squared norm of each eigen-direction's projected targets
    for g in GCV_GAMMAS:
        df = float((s / (s + g)).sum())
        if dual:
            rss = float(((g / (s + g)) ** 2 * py2).sum())
        else:
            rss = sum_y2 - float(((2 / (s + g) - s / (s + g) ** 2) * py2).sum())
        val = n * rss / max(n - df, 1e-9) ** 2
        if val < best_val:
            best, best_val = g, val
    return best


@torch.no_grad()
def sweep(stream: Stream, train_h: torch.Tensor, train_labels: torch.Tensor, test_h: torch.Tensor,
          dim: int, seed: int, gammas=GAMMAS, device: str = 'cpu', with_gcv: bool = True,
          projection_float64: bool = False) -> GridResult:
    """Closed-form F-OAL (FF features + SmoothProjection of size ``dim``) for every gamma.

    Args:
        stream: Seeded class-incremental stream.
        train_h: Cached FF train features [N, 768].
        train_labels: Original train labels [N].
        test_h: Cached FF test features.
        dim: Projection size D.
        seed: Projection seed (same as the stream seed, like the A0 runs).
        gammas: Grid of ridge parameters.
        device: Torch device for the linear algebra.
        with_gcv: Also run the GCV-selected gamma per task (E9).
        projection_float64: Project in float64 (tests); default float32 like FOALModel.

    Returns:
        ``GridResult`` with one task-accuracy matrix per gamma.
    """
    weight = SmoothProjection(train_h.shape[1], dim, seed=seed,
                              initialization='official_uniform').weight.to(device)
    if projection_float64:
        weight = weight.double()
    num_classes = len(stream.order)
    result = GridResult(stream.dataset, seed, dim, {g: [] for g in gammas})
    seen_ids: list[int] = []
    test_blocks: list[torch.Tensor] = []
    test_labels: list[torch.Tensor] = []
    slices: list[tuple[int, int]] = []
    G = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    B = torch.zeros((dim, num_classes), dtype=torch.float64, device=device)
    for spec in stream.specs:
        ids = list(spec.train_indices)
        seen_ids.extend(ids)
        z_task = project(train_h[ids], weight, device)
        y_task = torch.nn.functional.one_hot(stream.mapped(train_labels[ids]), num_classes).double().to(device)
        G += z_task.T @ z_task
        B += z_task.T @ y_task
        tid = stream.task_test_ids(spec)
        start = slices[-1][1] if slices else 0
        slices.append((start, start + len(tid)))
        test_blocks.append(project(test_h[tid], weight, device))
        test_labels.append(stream.mapped(torch.as_tensor(stream.test_labels[tid])))
        zt = torch.cat(test_blocks)
        yt = torch.cat(test_labels)
        n = len(seen_ids)
        if n < dim:  # dual form on the samples seen so far
            z_all = project(train_h[seen_ids], weight, device)
            y_all = torch.nn.functional.one_hot(stream.mapped(train_labels[seen_ids]), num_classes).double().to(device)
            evals, evecs = torch.linalg.eigh(z_all @ z_all.T)
            proj_y = evecs.T @ y_all                    # [n, C]
            cross = zt @ z_all.T @ evecs                # [n_test, n]
            sum_y2 = float((y_all ** 2).sum())
            dual = True
        else:
            evals, evecs = torch.linalg.eigh(G)
            proj_y = evecs.T @ B                        # [D, C]
            cross = zt @ evecs                          # [n_test, D]
            sum_y2 = float(n)                           # one-hot rows
            dual = False
        for g in gammas:
            scores = (cross / (evals + g)) @ proj_y
            result.matrices[g].append(_accuracy_per_task(scores, yt, slices))
        if with_gcv:
            g = _gcv_pick(evals, proj_y, n, sum_y2, dual)
            result.gcv_gammas.append(g)
            result.gcv_matrix.append(_accuracy_per_task((cross / (evals + g)) @ proj_y, yt, slices))
        del cross
    return result


@torch.no_grad()
def validation_scores(stream: Stream, train_h: torch.Tensor, train_labels: torch.Tensor, dim: int,
                      seed: int, gammas=GAMMAS, val_fraction: float = 0.2,
                      device: str = 'cpu', projection_float64: bool = False) -> dict[float, float]:
    """Online-legal selection data: fit on 80% of task 1's training data, score the other 20%.

    Returns:
        Validation accuracy of each gamma for this D (no test sample is touched).
    """
    weight = SmoothProjection(train_h.shape[1], dim, seed=seed,
                              initialization='official_uniform').weight.to(device)
    if projection_float64:
        weight = weight.double()
    spec = stream.specs[0]
    ids = np.asarray(spec.train_indices)
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_val = int(round(val_fraction * len(ids)))
    val_ids, fit_ids = ids[perm[:n_val]].tolist(), ids[perm[n_val:]].tolist()
    k = spec.total_seen_classes
    z_fit = project(train_h[fit_ids], weight, device)
    z_val = project(train_h[val_ids], weight, device)
    y_fit = torch.nn.functional.one_hot(stream.mapped(train_labels[fit_ids]), k).double().to(device)
    y_val = stream.mapped(train_labels[val_ids])
    if len(fit_ids) < dim:
        evals, evecs = torch.linalg.eigh(z_fit @ z_fit.T)
        proj_y, cross = evecs.T @ y_fit, z_val @ z_fit.T @ evecs
    else:
        evals, evecs = torch.linalg.eigh(z_fit.T @ z_fit)
        proj_y, cross = evecs.T @ (z_fit.T @ y_fit), z_val @ evecs
    return {g: float((((cross / (evals + g)) @ proj_y).argmax(1).cpu() == y_val).double().mean())
            for g in gammas}
