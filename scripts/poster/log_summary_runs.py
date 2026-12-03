"""Log one compact W&B run per poster experiment and dataset (P0-P9), offline.

The experiment scripts log one run per seed and setting (444 runs). For the poster, every
number should point to one run, so this script reads the result files under
``results/poster`` and writes one summary run per (experiment, dataset): the summary holds
the numbers printed on the poster (means over seeds 42/123/2026), a table holds the
per-seed rows, and the result files are attached as an artifact.

Every run is tagged ``poster`` and ``summary`` and grouped as ``poster_<experiment>``.
Runs stay offline until ``wandb sync`` is run by hand.

Usage:
    WANDB_DIR=<dir> python scripts/poster/log_summary_runs.py --results results/poster
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.poster.tracking import BASE_URL, ENTITY, PROJECT  # noqa: E402

SECTION = {
    'P0_feature_cache_check': 'footnote: cached features reproduce the reported A0',
    'P1_rls_equals_ridge': 'strength S1',
    'P2_head_swap': 'weakness W1 + strength S2 (time)',
    'P3_backbone_swap': 'weakness W1 + direction D1',
    'P4_class_imbalance': 'weakness W2 + direction D2',
    'P5_domain_drift': 'strength S3',
    'P6_gamma_dim_selection': 'other limit L1',
    'P7_float32_precision': 'other limit L2',
    'P8_label_swap': 'other limit L3',
    'P9_frozen_ceiling': 'weakness 2 (frozen backbone, near vs far) + direction 2 (first-task adaptation)',
    'P10_replay_forgetting': 'strength 2 (forgetting vs two replay methods) + strength 3 (memory, time on cached features)',
}
BACKBONE = {'augreg2_in21k_ft_in1k': 'augreg2 (paper)', 'augreg_in1k': 'augreg_in1k', 'lvd142m': 'DINOv2'}


def read(path: Path) -> list[dict]:
    """Rows of a csv file."""
    return list(csv.DictReader(path.open(encoding='utf-8')))


def ms(values: list[float]) -> tuple[float, float]:
    """Mean and sample std (0 for a single value)."""
    values = [float(v) for v in values]
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def log(exp: str, name: str, config: dict, summary: dict, table: list[dict], files: list[Path]) -> None:
    """Write one offline summary run with a per-seed table and the result files as an artifact."""
    import wandb
    os.environ['WANDB_MODE'] = 'offline'
    os.environ.setdefault('WANDB_BASE_URL', BASE_URL)
    os.environ.setdefault('WANDB_SILENT', 'true')
    run = wandb.init(project=PROJECT, entity=ENTITY, group=f'poster_{exp}', name=name, job_type='summary',
                     tags=['poster', 'summary', exp, *([config['dataset']] if 'dataset' in config else [])],
                     config={'experiment': exp, 'poster_section': SECTION[exp], 'seeds': [42, 123, 2026], **config},
                     reinit=True)
    if table:
        cols = list(table[0])
        run.log({'per_seed': wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in table])})
    run.summary.update({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})
    art = wandb.Artifact(f'{exp}-results', type='results')
    for f in files:
        art.add_file(str(f), name=f'{f.parent.name}/{f.name}')
    run.log_artifact(art)
    run.finish()
    print(name, json.dumps({k: summary[k] for k in list(summary)[:6]}))


def p0(root: Path) -> None:
    d = root / 'p0_feature_cache_check'
    rows = read(d / 'a0_check.csv')
    log('P0_feature_cache_check', 'P0_feature_cache_check', {},
        {'runs': len(rows), 'runs_matching': sum(r['match'] == 'True' for r in rows),
         'max_abs_diff_a_avg_pp': max(abs(float(r['diff_a_avg'])) for r in rows),
         'max_abs_diff_a_last_pp': max(abs(float(r['diff_a_last'])) for r in rows)},
        rows, [d / 'a0_check.csv', d / 'summary.json'])


def p1(root: Path) -> None:
    d = root / 'p1_rls_equals_ridge'
    rows = json.loads((d / 'results.json').read_text(encoding='utf-8'))
    summary = {f'{r["dataset"]}/{k}': r[k] for r in rows for k in
               ('relative_frobenius_diff', 'max_abs_diff', 'test_prediction_agreement', 'a_last_rls_pct')}
    log('P1_rls_equals_ridge', 'P1_rls_equals_ridge', {'seed_used': 42, 'gamma': 1.0}, summary,
        [{k: str(v) for k, v in r.items()} for r in rows], [d / 'results.json'])


def p2(root: Path) -> None:
    d = root / 'p2_head_swap'
    rows = read(d / 'runs.csv')
    for ds in ('cifar100', 'dtd', 'aircraft'):
        rs = [r for r in rows if r['dataset'] == ds]
        s = {}
        for h in ('foal', 'ranpac', 'slda', 'ncm'):
            hs = [r for r in rs if r['head'] == h]
            s[f'{h}/a_avg_mean'], s[f'{h}/a_avg_std'] = ms([r['a_avg'] for r in hs])
            s[f'{h}/a_last_mean'] = ms([r['a_last'] for r in hs])[0]
            s[f'{h}/seconds_mean'] = ms([r['seconds'] for r in hs])[0]
        foal = {r['seed']: float(r['a_avg']) for r in rs if r['head'] == 'foal'}
        ran = {r['seed']: float(r['a_avg']) for r in rs if r['head'] == 'ranpac'}
        s['ranpac_minus_foal/mean'], s['ranpac_minus_foal/std'] = ms([ran[k] - foal[k] for k in foal])
        s['ranpac_minus_foal/seeds_positive'] = sum(ran[k] > foal[k] for k in foal)
        log('P2_head_swap', f'P2_head_swap_{ds}', {'dataset': ds, 'backbone': 'augreg2_in21k_ft_in1k'}, s,
            [{k: r[k] for k in ('head', 'seed', 'a_avg', 'a_last', 'forgetting', 'seconds')} for r in rs],
            [d / 'runs.csv', d / 'summary.json'])


def p3(root: Path) -> None:
    d = root / 'p3_backbone_swap'
    rows = read(root / 'p2_head_swap' / 'runs.csv') + read(d / 'augreg_in1k' / 'runs.csv') + read(d / 'lvd142m' / 'runs.csv')
    for ds in ('cifar100', 'dtd', 'aircraft'):
        rs = [r for r in rows if r['dataset'] == ds and r['head'] in ('foal', 'slda', 'ncm')]
        mean = lambda b, h: ms([r['a_avg'] for r in rs if r['backbone'] == b and r['head'] == h])[0]  # noqa: E731
        s = {f'{BACKBONE[b]}/{h}/a_avg_mean': mean(b, h) for b in BACKBONE for h in ('foal', 'slda', 'ncm')}
        ranpac = ms([r['a_avg'] for r in rows if r['dataset'] == ds and r['head'] == 'ranpac'])[0]
        s['gain/backbone_augreg2_to_dinov2'] = mean('lvd142m', 'foal') - mean('augreg2_in21k_ft_in1k', 'foal')
        s['gain/head_foal_to_ranpac'] = ranpac - mean('augreg2_in21k_ft_in1k', 'foal')
        s['loss/backbone_augreg2_to_in1k'] = mean('augreg2_in21k_ft_in1k', 'foal') - mean('augreg_in1k', 'foal')
        s['swing/backbone_in1k_to_dinov2'] = mean('lvd142m', 'foal') - mean('augreg_in1k', 'foal')
        log('P3_backbone_swap', f'P3_backbone_swap_{ds}', {'dataset': ds, 'backbones': list(BACKBONE)}, s,
            [{'backbone': BACKBONE[r['backbone']], **{k: r[k] for k in ('head', 'seed', 'a_avg', 'a_last')}} for r in rs],
            [d / 'augreg_in1k' / 'runs.csv', d / 'lvd142m' / 'runs.csv'])


def p4(root: Path) -> None:
    d = root / 'p4_class_imbalance'
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    for ds in ('cifar100', 'aircraft'):
        intra = summ[ds]['intra']
        s = {f'{key}/{m}': v[m] for key, v in intra.items() for m in ('a_avg', 'few')}
        s.update({f'verdict/{k}': v for k, v in summ[ds]['w5'].items()})
        table = [{'head': k.split('/')[0], 'rho': k.split('/')[1][3:], **{m: round(v[m], 4) for m in
                  ('a_avg', 'a_last', 'many', 'medium', 'few')}} for k, v in intra.items()]
        log('P4_class_imbalance', f'P4_class_imbalance_{ds}', {'dataset': ds, 'profile': 'intra',
            'note': 'few = rarest third of the classes; means over 3 seeds'}, s, table,
            [d / 'runs.csv', d / 'summary.json'])


def p5(root: Path) -> None:
    d = root / 'p5_domain_drift'
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    s = {f'{h}/{m}': v for h, ms_ in summ['per_head'].items() for m, v in ms_.items()}
    s.update({f'verdict/{k}': v for k, v in summ['w6'].items()})
    rows = read(d / 'runs.csv')
    log('P5_domain_drift', 'P5_domain_drift_dtd', {'dataset': 'dtd',
        'domains': ['clean', 'blur', 'noise', 'gray', 'lowres']}, s,
        [{k: r[k] for k in ('head', 'seed', 'final_all_domains', 'final_last_domain', 'current_domain_mean')} for r in rows],
        [d / 'runs.csv', d / 'summary.json'])


def p6(root: Path) -> None:
    d = root / 'p6_gamma_dim_selection'
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    for ds in ('cifar100', 'dtd', 'aircraft'):
        ps = summ[ds]['per_seed']
        s = {'default_gamma1_D1000/a_avg_mean': ms([p['default'] for p in ps])[0],
             'test_pick/a_avg_mean': ms([p['test_pick']['a_avg'] for p in ps])[0],
             'val_pick/a_avg_mean': ms([p['val_pick']['a_avg'] for p in ps])[0],
             'gcv_D1000/a_avg_mean': ms([p['gcv_d1000'] for p in ps])[0],
             'optimism/mean': summ[ds]['optimism_mean'], 'optimism/std': summ[ds]['optimism_std'],
             'default/std_over_seeds': summ[ds]['a_avg_std_over_seeds_default']}
        table = [{'seed': p['seed'], 'default': p['default'], 'test_pick_gamma': p['test_pick']['gamma'],
                  'test_pick_dim': p['test_pick']['dim'], 'test_pick_a_avg': p['test_pick']['a_avg'],
                  'val_pick_gamma': p['val_pick']['gamma'], 'val_pick_dim': p['val_pick']['dim'],
                  'val_pick_a_avg': p['val_pick']['a_avg'], 'gcv_d1000': p['gcv_d1000']} for p in ps]
        log('P6_gamma_dim_selection', f'P6_gamma_dim_selection_{ds}', {'dataset': ds}, s, table,
            [d / 'grid.csv', d / 'summary.json'])


def p7(root: Path) -> None:
    d = root / 'p7_float32_precision'
    rows = read(d / 'runs.csv')
    for ds in ('cifar100', 'aircraft'):
        rs = [r for r in rows if r['dataset'] == ds]
        keys = sorted({(r['dim'], r['gamma'], r['dtype'], r['form'], r['batch_size']) for r in rs})
        s = {}
        for dim, g, dt, form, bs in keys:
            sel = [r for r in rs if (r['dim'], r['gamma'], r['dtype'], r['form'], r['batch_size']) == (dim, g, dt, form, bs)]
            tag = f'D{dim}/gamma{float(g):g}/{dt}/{form}/b{bs}'
            s[f'{tag}/a_avg_mean'] = ms([r['a_avg'] for r in sel])[0]
            s[f'{tag}/w_rel_err_final_max'] = max(float(r['w_rel_err_final']) for r in sel)
        log('P7_float32_precision', f'P7_float32_precision_{ds}', {'dataset': ds}, s,
            [{k: r[k] for k in ('seed', 'dim', 'gamma', 'dtype', 'form', 'batch_size', 'a_avg', 'w_rel_err_final',
                                'r_min_eig')} for r in rs], [d / 'runs.csv'])


def p8(root: Path) -> None:
    d = root / 'p8_label_swap'
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    s = {f'{h}/{m}': v for h, ms_ in summ['per_head'].items() for m, v in ms_.items()}
    s.update({f'verdict/{k}': v for k, v in summ['w6_real_drift'].items()})
    log('P8_label_swap', 'P8_label_swap_dtd', {'dataset': 'dtd', 'relabelled_classes': '20 of 40'}, s,
        read(d / 'runs.csv'), [d / 'runs.csv', d / 'summary.json'])


def p9(root: Path) -> None:
    d = root / 'p9_frozen_ceiling'
    if not (d / 'summary.json').exists():
        print('P9: no summary.json yet, skipped')
        return
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    rows = read(d / 'runs.csv')
    verdict = {f'{k}/{m}': v for k in ('gate', 'weakness2', 'direction2') for m, v in summ.get(k, {}).items()}
    files = [d / 'PLAN.md', d / 'runs.csv', d / 'summary.json'] + sorted(d.glob('finetune_*.json'))
    for ds, per in summ['per_dataset'].items():
        log('P9_frozen_ceiling', f'P9_frozen_ceiling_{ds}', {'dataset': ds, 'head': 'foal', 'D': 1000, 'gamma': 1.0},
            {**{f'{k}_mean': v for k, v in per.items()}, **verdict},
            [r for r in rows if r['dataset'] == ds], files)


def p10(root: Path) -> None:
    d = root / 'p10_replay_forgetting'
    if not (d / 'summary.json').exists():
        print('P10: no summary.json yet, skipped')
        return
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    rows = read(d / 'runs.csv')
    for ds in ('cifar100', 'dtd'):
        s = {f'{k.split("/")[1]}/{m}': v for k, per in summ.items() if k.startswith(ds + '/') for m, v in per.items()}
        log('P10_replay_forgetting', f'P10_replay_forgetting_{ds}',
            {'dataset': ds, 'buffer': 5000, 'derpp_alpha': 0.1, 'derpp_beta': 0.5, 'seeds': '42,123,2026'},
            s, [r for r in rows if r['dataset'] == ds], [d / 'PLAN.md', d / 'runs.csv', d / 'summary.json'])


def main() -> None:
    """Write every summary run (or only the experiments named in ``--only``)."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', default='results/poster')
    parser.add_argument('--only', default='', help='comma-separated, e.g. p10 (default: all)')
    args = parser.parse_args()
    root = Path(args.results)
    fns = (p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10)
    only = {x.strip() for x in args.only.split(',') if x.strip()}
    for fn in fns:
        if not only or fn.__name__ in only:
            fn(root)


if __name__ == '__main__':
    main()
