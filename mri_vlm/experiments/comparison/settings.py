"""Build worker configs from the frozen FP16 baseline."""
from copy import deepcopy
import json

from mri_vlm import naming
from mri_vlm.common import REPO
from mri_vlm.experiments.label_scoring.settings import LABEL_TOKEN_IDS

REFERENCE = REPO/'experiments/06-baseline-benchmark/runs/13932242'
VARIANTS = {'step10':['baseline','int8','nf4'], 'step12':['baseline','image1024','combined']}


def read(path):
    return json.loads(path.read_text())


def baseline_config():
    bc = read(REPO/naming.config_path('step6'))
    frozen = read(REFERENCE/'frozen-baseline.json')
    if naming.upgrade_config(frozen['config']) != bc or frozen['batch_size'] != 4:
        raise ValueError('Frozen FP16 baseline changed')
    return bc


def settings(stage):
    cfg = read(REPO/naming.config_path(stage))
    names = VARIANTS[stage]
    expected = dict(stage=stage, variants=names, seeds=[42,43,44], batch_size=4,
                    trial_orders=[names[i:]+names[:i] for i in range(3)],
                    warmup_batches=10, measured_batches=50, stage_batches_per_trial=10,
                    quality_max_macro_f1_drop=0.02, quality_max_invalid_count=0)
    if any(cfg[k] != v for k,v in expected.items()):
        raise ValueError('Frozen protocol or counterbalanced order changed')
    return cfg


def inference_config(baseline, variant, seed=None):
    if variant not in set(VARIANTS['step10'] + VARIANTS['step12']):
        raise ValueError('Unrecognized setting')
    cfg = deepcopy(baseline)
    cfg['processor_longest_edge'] = 1024 if variant in ('image1024','combined') else 2048
    if variant in ('int8','nf4'):
        cfg['weight_precision'] = variant
    if variant == 'combined':
        cfg.update(decode='label-scoring', label_token_ids=dict(LABEL_TOKEN_IDS))
    if seed is not None:
        if seed not in cfg['benchmark']['baseline_seeds']:
            raise ValueError('Unrecognized seed')
        cfg['benchmark']['baseline_seeds'] = [seed]
    return cfg


def workers(cfg, bc):
    for seed,order in zip(cfg['seeds'], cfg['trial_orders'], strict=True):
        for name in order:
            yield f'{name}-seed{seed}', 'baseline', inference_config(bc, name, seed)
    for mode in ('quality','stages'):
        for name in cfg['variants']:
            yield f'{name}-{mode}', mode, inference_config(bc, name)
