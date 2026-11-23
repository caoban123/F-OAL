"""Unit tests for the poster experiments: stream replay and replacement heads (E1, E3)."""
from __future__ import annotations

import numpy as np
import torch

from src.foal.datasets import make_class_order, make_task_specs
from src.foal.poster.heads import NCMHead, RanPACHead, SLDAHead
from src.foal.poster.stream import FOALHead, Stream, run_stream


def toy_stream(num_classes=6, per_class=30, dim=16, seed=0):
    """Gaussian blobs split into 3 tasks of 2 classes."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (num_classes, dim))
    y_train = np.repeat(np.arange(num_classes), per_class)
    y_test = np.repeat(np.arange(num_classes), per_class // 2)
    x_train = torch.tensor(centers[y_train] + rng.normal(0, 1, (len(y_train), dim)), dtype=torch.float32)
    x_test = torch.tensor(centers[y_test] + rng.normal(0, 1, (len(y_test), dim)), dtype=torch.float32)
    order = make_class_order(num_classes, seed)
    specs = make_task_specs(y_train, y_test, order, 2)
    stream = Stream('toy', seed, order, specs, {o: i for i, o in enumerate(order)}, y_test)
    return stream, x_train, torch.as_tensor(y_train), x_test


def test_rls_stream_equals_one_shot_ridge():
    """S1: after the stream, RLS weights equal the closed-form ridge solution."""
    stream, x, y, xt = toy_stream()
    head = FOALHead(feature_dim=16, projection=True, dim=40, seed=1, gamma=0.5, projection_float64=True)
    run_stream(head, stream, x, y, xt)
    ids = [i for s in stream.specs for i in s.train_indices]
    z = head.transform(x[ids]).double()
    target = torch.nn.functional.one_hot(stream.mapped(y[ids]), 6).double()
    w = torch.linalg.solve(z.T @ z + 0.5 * torch.eye(40, dtype=torch.float64), z.T @ target)
    assert torch.linalg.norm(head.rls.W - w) / torch.linalg.norm(w) < 1e-10


def test_ncm_prototypes_are_class_means():
    """NCM keeps exact class means of everything seen."""
    stream, x, y, xt = toy_stream()
    head = NCMHead(feature_dim=16)
    out = run_stream(head, stream, x, y, xt)
    mapped = stream.mapped(y)
    for c in range(6):
        assert torch.allclose(head.prototypes()[c], x[mapped == c].double().mean(0), atol=1e-10)
    assert out['last_accuracy'] > 0.9


def test_slda_means_exact_and_covariance_psd():
    """SLDA running means are exact; the running covariance stays symmetric PSD."""
    stream, x, y, xt = toy_stream()
    head = SLDAHead(feature_dim=16)
    out = run_stream(head, stream, x, y, xt)
    mapped = stream.mapped(y)
    for c in range(6):
        assert torch.allclose(head.means[c], x[mapped == c].double().mean(0), atol=1e-10)
    assert torch.allclose(head.sigma, head.sigma.T)
    assert torch.linalg.eigvalsh(head.sigma).min() > -1e-10
    assert out['last_accuracy'] > 0.9


def test_ranpac_solution_is_ridge_on_all_seen_data():
    """RanPAC weights equal ridge on all random features seen with the last chosen lambda."""
    stream, x, y, xt = toy_stream()
    head = RanPACHead(feature_dim=16, m=64, seed=3, lambdas=(0.1, 1.0, 10.0))
    out = run_stream(head, stream, x, y, xt)
    ids = [i for s in stream.specs for i in s.train_indices]
    h = head.transform(x[ids])
    target = torch.nn.functional.one_hot(stream.mapped(y[ids]), 6).double()
    lam = head.chosen_lambdas[-1]
    w = torch.linalg.solve(h.T @ h + lam * torch.eye(64, dtype=torch.float64), h.T @ target)
    assert torch.allclose(head.W, w, atol=1e-8)
    assert len(head.chosen_lambdas) == 3 and out['last_accuracy'] > 0.9


def test_closed_form_sweep_matches_rls_stream():
    """E5 grid: the eigendecomposition path reproduces the RLS stream (primal and dual forms)."""
    from src.foal.poster.ridge_grid import sweep, validation_scores
    stream, x, y, xt = toy_stream()
    for dim in (20, 200):  # 20 < samples seen (primal), 200 > samples (dual)
        head = FOALHead(feature_dim=16, projection=True, dim=dim, seed=2, gamma=0.5, projection_float64=True)
        ref = run_stream(head, stream, x, y, xt)['task_matrix']
        res = sweep(stream, x.double(), y, xt.double(), dim=dim, seed=2, gammas=(0.5,), projection_float64=True)
        assert np.allclose(np.asarray(res.matrices[0.5][-1]), np.asarray(ref[-1]), atol=1e-12)
        assert len(res.gcv_gammas) == len(stream.specs)
        val = validation_scores(stream, x.double(), y, dim=dim, seed=2, gammas=(0.5, 5.0), projection_float64=True)
        assert set(val) == {0.5, 5.0} and all(0 <= v <= 1 for v in val.values())
