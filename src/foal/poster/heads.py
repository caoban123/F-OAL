"""Replacement classifiers on the same frozen ViT features (poster experiment E3).

Each head is re-implemented from the description in its paper (no code copied):

* ``NCMHead``: nearest class mean with cosine similarity, the prototype classifier of
  SimpleCIL (Zhou et al., "Revisiting Class-Incremental Learning with Pre-Trained
  Models: Generalizability and Adaptivity are All You Need", 2023, Sec. 3).
* ``SLDAHead``: Deep Streaming LDA (Hayes & Kanan, "Lifelong Machine Learning with
  Deep Streaming Linear Discriminant Analysis", CLVision 2020, Eqs. 1-4): running class
  means and a running shared covariance updated one sample at a time, prediction with
  the shrunk precision matrix ``[(1 - eps) Sigma + eps I]^-1``.
* ``RanPACHead``: phase 2 of RanPAC (McDonnell et al., "RanPAC: Random Projections and
  Pre-trained Models for Continual Learning", NeurIPS 2023, Sec. 4): fixed Gaussian
  random projection to M dimensions + ReLU, running Gram matrix ``G`` and ``C = H^T Y``,
  ridge solution ``W = (G + lambda I)^-1 C`` with ``lambda`` chosen at the end of each
  task by the lowest mean squared error on a held-out 20% of that task's training data
  (never on test data).

All heads follow the ``Head`` interface of ``stream.py``: one pass, mini-batches of 10,
no replay of earlier samples (only sufficient statistics are kept).
"""
from __future__ import annotations

import numpy as np
import torch


class NCMHead:
    """Nearest class mean with cosine similarity (SimpleCIL prototypes)."""

    def __init__(self, feature_dim: int = 768):
        self.sums = torch.zeros((0, feature_dim), dtype=torch.float64)
        self.counts = torch.zeros(0, dtype=torch.float64)

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Allocate prototypes for the new classes."""
        new = total_classes - self.sums.shape[0]
        if new > 0:
            self.sums = torch.cat([self.sums, torch.zeros((new, self.sums.shape[1]), dtype=torch.float64)])
            self.counts = torch.cat([self.counts, torch.zeros(new, dtype=torch.float64)])

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Accumulate per-class feature sums and counts."""
        self.sums.index_add_(0, y, x.double())
        self.counts.index_add_(0, y, torch.ones(len(y), dtype=torch.float64))

    def end_task(self) -> None:
        """Prototypes are always current; nothing to finalize."""

    def prototypes(self) -> torch.Tensor:
        """Return the class means, shape [classes, D]."""
        return self.sums / self.counts.clamp_min(1).unsqueeze(1)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Cosine similarity between samples and class means."""
        p = torch.nn.functional.normalize(self.prototypes(), dim=1)
        return torch.nn.functional.normalize(x.double(), dim=1) @ p.T


class SLDAHead:
    """Deep Streaming LDA (Hayes & Kanan 2020) with shrinkage ``eps`` (paper default 1e-4)."""

    def __init__(self, feature_dim: int = 768, shrinkage: float = 1e-4):
        self.d = feature_dim
        self.eps = shrinkage
        self.means = torch.zeros((0, feature_dim), dtype=torch.float64)
        self.counts = torch.zeros(0, dtype=torch.float64)
        self.sigma = torch.zeros((feature_dim, feature_dim), dtype=torch.float64)
        self.t = 0  # number of samples seen
        self._cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Allocate means for the new classes."""
        new = total_classes - self.means.shape[0]
        if new > 0:
            self.means = torch.cat([self.means, torch.zeros((new, self.d), dtype=torch.float64)])
            self.counts = torch.cat([self.counts, torch.zeros(new, dtype=torch.float64)])

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Paper Eqs. 1-2, one sample at a time: covariance with the old mean, then the mean."""
        x = x.double()
        for i in range(len(y)):
            k = int(y[i])
            diff = (x[i] - self.means[k]).unsqueeze(1)
            delta = (self.t / (self.t + 1)) * (diff @ diff.T)
            self.sigma = (self.t * self.sigma + delta) / (self.t + 1)
            self.means[k] = (self.counts[k] * self.means[k] + x[i]) / (self.counts[k] + 1)
            self.counts[k] += 1
            self.t += 1
        self._cache = None

    def end_task(self) -> None:
        """Precompute the linear classifier used for prediction."""
        self._weights()

    def _weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Paper Eqs. 3-4: ``W = Lambda mu``, ``b = -0.5 mu^T Lambda mu``."""
        if self._cache is None:
            precision = torch.linalg.inv((1 - self.eps) * self.sigma
                                         + self.eps * torch.eye(self.d, dtype=torch.float64))
            w = self.means @ precision  # [classes, D]
            b = -0.5 * (w * self.means).sum(dim=1)
            self._cache = (w, b)
        return self._cache

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Linear discriminant scores."""
        w, b = self._weights()
        return x.double() @ w.T + b


class RanPACHead:
    """RanPAC phase 2: random projection + ReLU + ridge with lambda chosen on held-out train data.

    Args:
        feature_dim: Input feature dimension (768).
        m: Random projection dimension (paper: 10,000).
        seed: Seed of the Gaussian projection N(0, 1).
        lambdas: Candidate ridge parameters (paper searches powers of 10).
        val_fraction: Fraction of the current task held out to choose lambda.
        device: Device for the M x M algebra.
    """

    def __init__(self, feature_dim: int = 768, m: int = 10000, seed: int = 42,
                 lambdas: tuple[float, ...] = tuple(10.0 ** k for k in range(-8, 14)),
                 val_fraction: float = 0.2, device: str = 'cpu'):
        gen = torch.Generator().manual_seed(seed)
        self.proj = torch.randn(feature_dim, m, generator=gen, dtype=torch.float32)
        self.m = m
        self.seed = seed
        self.lambdas = lambdas
        self.val_fraction = val_fraction
        self.device = torch.device(device)
        self.G = torch.zeros((m, m), dtype=torch.float64, device=self.device)
        self.C = torch.zeros((m, 0), dtype=torch.float64, device=self.device)
        self.task_x: list[torch.Tensor] = []
        self.task_y: list[torch.Tensor] = []
        self.W: torch.Tensor | None = None
        self.chosen_lambdas: list[float] = []

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """``ReLU(x P)`` in float64 on the head's device."""
        return torch.relu(x.float() @ self.proj).double().to(self.device)

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Add target columns for the new classes."""
        new = total_classes - self.C.shape[1]
        if new > 0:
            self.C = torch.cat([self.C, torch.zeros((self.m, new), dtype=torch.float64, device=self.device)], 1)
        self.task_x, self.task_y = [], []

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Buffer the current task's batches (as RanPAC does to choose lambda).

        ``G`` and ``C`` are sums over samples, so adding the task's ``H^T H`` and ``H^T Y``
        at the end of the task equals adding them batch by batch; earlier tasks are never
        revisited.
        """
        self.task_x.append(x)
        self.task_y.append(y)

    def _choose_lambda(self) -> float:
        """Fit on 80% of the current task, pick the lambda with the lowest MSE on the other 20%.

        RanPAC selects lambda by the regression loss on held-out data; accuracy would tie
        for many lambdas on small tasks and favour degenerate, almost unregularized fits.
        """
        x = torch.cat(self.task_x)
        y = torch.cat(self.task_y)
        rng = np.random.default_rng(self.seed + len(self.chosen_lambdas))
        perm = torch.as_tensor(rng.permutation(len(y)))
        n_val = max(1, int(round(self.val_fraction * len(y))))
        val, fit = perm[:n_val], perm[n_val:]
        h_fit = self.transform(x[fit])
        h_val = self.transform(x[val])
        classes = self.C.shape[1]
        y_fit = torch.nn.functional.one_hot(y[fit], classes).double().to(self.device)
        # Dual form: the fit set has fewer rows than M, so solve in the N x N kernel space.
        kernel = h_fit @ h_fit.T
        evals, evecs = torch.linalg.eigh(kernel)
        proj_y = evecs.T @ y_fit
        cross = h_val @ h_fit.T @ evecs
        y_val = torch.nn.functional.one_hot(y[val], classes).double().to(self.device)
        mses = []
        for lam in self.lambdas:
            pred = (cross / (evals.clamp_min(0) + lam)) @ proj_y
            mses.append(float(((pred - y_val) ** 2).mean()))
        # When the task has fewer samples than M, tiny lambdas give the same held-out MSE up to
        # float noise but leave G + lambda I near-singular (G has rank < M). Among lambdas within
        # a relative 1e-6 of the best MSE, take the largest (the most stable solve).
        best_mse = min(mses)
        return float(max(lam for lam, mse in zip(self.lambdas, mses) if mse <= best_mse * (1 + 1e-6)))

    def end_task(self) -> None:
        """Add the task to ``G``/``C``, choose lambda on held-out task data, solve the ridge system."""
        x = torch.cat(self.task_x)
        y = torch.cat(self.task_y)
        for s in range(0, len(y), 2048):
            h = self.transform(x[s:s + 2048])
            self.G += h.T @ h
            self.C += h.T @ torch.nn.functional.one_hot(y[s:s + 2048], self.C.shape[1]).double().to(self.device)
        lam = self._choose_lambda()
        self.chosen_lambdas.append(lam)
        eye = torch.eye(self.m, dtype=torch.float64, device=self.device)
        self.W = torch.linalg.solve(self.G + lam * eye, self.C)
        self.task_x, self.task_y = [], []

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Ridge scores in the random-feature space."""
        return (self.transform(x) @ self.W).cpu()


class BalancedRidgeHead:
    """F-OAL with class-balanced sample weights (AIR-style re-weighting, poster E11).

    Re-implements only the analytic re-weighting idea of AIR (Fang et al., "AIR: Analytic
    Imbalance Rectifier for Continual Learning", arXiv 2408.10349): every sample of class
    ``c`` gets weight ``pi_c = N / (K * N_c)`` (``N`` samples and ``K`` classes seen so far),
    so the total weight is preserved and balanced data gives back plain F-OAL. Per-class
    Gram matrices ``G_c`` and feature sums are kept (no samples), and the weighted ridge
    ``W = (sum_c pi_c G_c + gamma I)^-1 [pi_c s_c]_c`` is solved at the end of each task.

    Args:
        dim: Projection size D (F-OAL: 1000).
        seed: Seed of the SmoothProjection (same map as F-OAL).
        gamma: Ridge parameter (F-OAL: 1).
        feature_dim: Input feature size (768).
    """

    def __init__(self, dim: int = 1000, seed: int = 42, gamma: float = 1.0, feature_dim: int = 768):
        from src.foal.projection import SmoothProjection
        self.projection = SmoothProjection(feature_dim, dim, seed=seed, initialization='official_uniform')
        self.dim, self.gamma = dim, gamma
        self.grams: dict[int, torch.Tensor] = {}
        self.sums: dict[int, torch.Tensor] = {}
        self.counts: dict[int, int] = {}
        self.classes = 0
        self.W: torch.Tensor | None = None

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """SmoothProjection in float32 (as F-OAL), returned in float64."""
        with torch.no_grad():
            return self.projection(x).double()

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Register the number of output classes."""
        self.classes = total_classes

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Accumulate per-class Gram matrices, feature sums and counts."""
        h = self.transform(x)
        for c in y.unique().tolist():
            hc = h[y == c]
            if c not in self.grams:
                self.grams[c] = torch.zeros((self.dim, self.dim), dtype=torch.float64)
                self.sums[c] = torch.zeros(self.dim, dtype=torch.float64)
                self.counts[c] = 0
            self.grams[c] += hc.T @ hc
            self.sums[c] += hc.sum(0)
            self.counts[c] += len(hc)

    def weights(self) -> dict[int, float]:
        """AIR weights ``pi_c = N / (K N_c)`` over the classes seen so far."""
        n = sum(self.counts.values())
        k = len(self.counts)
        return {c: n / (k * nc) for c, nc in self.counts.items()}

    def end_task(self) -> None:
        """Solve the class-balanced ridge system."""
        pi = self.weights()
        A = self.gamma * torch.eye(self.dim, dtype=torch.float64)
        C = torch.zeros((self.dim, self.classes), dtype=torch.float64)
        for c, g in self.grams.items():
            A += pi[c] * g
            C[:, c] = pi[c] * self.sums[c]
        self.W = torch.linalg.solve(A, C)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Linear scores of the balanced ridge classifier."""
        return self.transform(x) @ self.W


class ForgettingRidgeHead:
    """F-OAL with an exponential forgetting factor (poster E12, direction for W6).

    Classic exponentially weighted least squares (Haykin, "Adaptive Filter Theory", RLS with
    forgetting factor): after every mini-batch the sufficient statistics decay,
    ``G <- lam G + H^T H`` and ``C <- lam C + H^T Y``, and the classifier is the ridge
    solution ``W = (G + gamma I)^-1 C``. Keeping ``gamma`` fixed (instead of letting the
    initial ``R_0 = I / gamma`` decay as in the textbook recursion) keeps the system well
    conditioned. ``lam = 1`` is exactly F-OAL. ``W`` is solved lazily before scoring.

    Args:
        dim: Projection size D (F-OAL: 1000).
        seed: Seed of the SmoothProjection (same map as F-OAL).
        lam: Forgetting factor per mini-batch, in (0, 1].
        gamma: Ridge parameter (F-OAL: 1).
        feature_dim: Input feature size (768).
    """

    def __init__(self, dim: int = 1000, seed: int = 42, lam: float = 0.99, gamma: float = 1.0,
                 feature_dim: int = 768):
        from src.foal.projection import SmoothProjection
        self.projection = SmoothProjection(feature_dim, dim, seed=seed, initialization='official_uniform')
        self.dim, self.lam, self.gamma = dim, lam, gamma
        self.G = torch.zeros((dim, dim), dtype=torch.float64)
        self.C = torch.zeros((dim, 0), dtype=torch.float64)
        self._W: torch.Tensor | None = None

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """SmoothProjection in float32 (as F-OAL), returned in float64."""
        with torch.no_grad():
            return self.projection(x).double()

    def start_task(self, total_classes: int, task_id: int) -> None:
        """Add target columns for new classes."""
        new = total_classes - self.C.shape[1]
        if new > 0:
            self.C = torch.cat([self.C, torch.zeros((self.dim, new), dtype=torch.float64)], 1)

    def fit_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Decay the statistics, then add the mini-batch."""
        h = self.transform(x)
        self.G = self.lam * self.G + h.T @ h
        self.C = self.lam * self.C + h.T @ torch.nn.functional.one_hot(y, self.C.shape[1]).double()
        self._W = None

    def end_task(self) -> None:
        """Solve the ridge system for the current statistics."""
        self._W = torch.linalg.solve(self.G + self.gamma * torch.eye(self.dim, dtype=torch.float64), self.C)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Linear scores (solves first if the statistics changed)."""
        if self._W is None:
            self.end_task()
        return self.transform(x) @ self._W
