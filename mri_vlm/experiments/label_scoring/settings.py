"""Fixed one-factor decode protocol: the same 1,024 px inputs, generate vs label scoring."""
from copy import deepcopy

VARIANTS = ('generate', 'label_scoring')
LABEL_TOKEN_IDS = {'glioma': 45804, 'meningioma': 21290, 'notumor': 441, 'pituitary': 29961}


def inference_config(baseline, cfg, variant, seed=None):
    if cfg['batch_size'] != 4 or cfg['seeds'] != [42, 43, 44]:
        raise ValueError('Label scoring requires batch size 4 and seeds 42, 43 and 44')
    if cfg['processor_longest_edge'] != 1024:
        raise ValueError('Both decode settings use the selected 1,024 px image budget')
    if cfg['trial_orders'] != [['generate', 'label_scoring'], ['label_scoring', 'generate'], ['generate', 'label_scoring']]:
        raise ValueError('Paired trial order changed')
    if cfg['warmup_batches'] != 10 or cfg['measured_batches'] != 50 or cfg['stage_batches_per_trial'] != 10:
        raise ValueError('Frozen measurement counts changed')
    if cfg['quality_max_macro_f1_drop'] != 0.02 or cfg['quality_max_invalid_count'] != 0:
        raise ValueError('Quality gate changed')
    if cfg['label_token_ids'] != LABEL_TOKEN_IDS:
        raise ValueError('Pinned label tokens changed')
    if variant not in VARIANTS:
        raise ValueError('Unknown decode variant')
    if seed is not None and seed not in cfg['seeds']:
        raise ValueError('Unknown timing seed')
    result = deepcopy(baseline)
    result['processor_longest_edge'] = cfg['processor_longest_edge']
    if variant == 'label_scoring':
        result['decode'] = 'label-scoring'
        result['label_token_ids'] = dict(cfg['label_token_ids'])
    if seed is not None:
        result['benchmark']['baseline_seeds'] = [seed]
    return result
