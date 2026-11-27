"""Offline Weights & Biases logging for the poster runs (tag ``poster``).

Runs are written in offline mode under ``wandb/`` (git-ignored) and published later with
``wandb sync wandb/offline-run-*``, so nothing reaches the shared project until the team
decides to. Every run carries the tag ``poster`` plus the experiment id (P1, P2, ...),
so the poster lab is separated from the reproduction lab at a glance.
"""
from __future__ import annotations

import os
from typing import Any

PROJECT = 'hcmus-foal-reproduction'
ENTITY = 'caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm'
BASE_URL = 'https://api.forge.coreweave.com'


def log_run(name: str, experiment: str, config: dict[str, Any], summary: dict[str, Any],
            task_matrix: list[list[float]] | None = None, extra_tags: tuple[str, ...] = ()) -> str | None:
    """Write one offline W&B run and return its local directory (None if wandb is missing).

    Args:
        name: Run name, e.g. ``p2_ncm_aircraft_augreg2_in21k_ft_in1k_seed42``.
        experiment: Experiment id used as group and tag (``P1_rls_equals_ridge``, ``P2_head_swap``...).
        config: Hyperparameters and provenance of the run.
        summary: Final metrics (percentages).
        task_matrix: Optional accuracy matrix; logged as one step per task.
        extra_tags: Additional tags (dataset, head...).
    """
    try:
        import wandb
    except ImportError:
        return None
    os.environ['WANDB_MODE'] = 'offline'
    os.environ.setdefault('WANDB_BASE_URL', BASE_URL)
    os.environ.setdefault('WANDB_SILENT', 'true')
    run = wandb.init(project=PROJECT, entity=ENTITY, group=f'poster_{experiment}', name=name,
                     tags=['poster', experiment, *extra_tags], config=config, reinit=True)
    if task_matrix:
        for t, row in enumerate(task_matrix, start=1):
            step = {'task': t, 'stage_accuracy_pct': 100 * sum(row) / len(row)}
            step.update({f'task_acc_pct/task_{i}': 100 * v for i, v in enumerate(row, start=1)})
            run.log(step)
    for k, v in summary.items():
        run.summary[k] = v
    run_dir = run.dir
    run.finish()
    return run_dir
