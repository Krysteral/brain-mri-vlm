"""Recompute validation scores, matched timings, memory and profile summaries from raw records."""
import argparse
import json
from pathlib import Path

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO, assert_matches, read_csv, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.baseline_benchmark.verify import verify_timings
from mri_vlm.experiments.comparison.settings import REFERENCE, baseline_config, read, settings, workers
from mri_vlm.experiments.image_size.settings import comparison
from mri_vlm.experiments.stage_profile.verify import output_equal
from mri_vlm.inference.prediction_check import verify_predictions
from mri_vlm.inference.stage_timing import stage_times, summarize_stages
from mri_vlm.inference.workload import summarize


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_model(info, cfg):
    if not info['all_parameters_cuda0'] or info['remaining_lora_modules']:
        raise ValueError('Model is offloaded or still contains LoRA adapters')
    precision = cfg.get('weight_precision', 'fp16')
    expected = {'fp16':set(), 'int8':{'Linear8bitLt'}, 'nf4':{'Linear4bit'}}[precision]
    if info['weight_precision'] != precision or set(info['quantized_modules'].values()) != expected:
        raise ValueError('Incorrect weight precision')
    if precision == 'fp16' and not info['all_parameters_fp16']:
        raise ValueError('Expected FP16 baseline')
    if precision == 'nf4':
        q = info['quantization_config']
        if q['bnb_4bit_quant_type'] != 'nf4' or not q['bnb_4bit_use_double_quant'] or q['bnb_4bit_compute_dtype'] != 'float16':
            raise ValueError('Unexpected NF4 settings')


def verify_stages(folder, timed, cfg):
    samples = lines(folder/'samples.jsonl')
    expected = [(t,seed,phase,i) for t,seed in enumerate(cfg['seeds'])
                for phase,count in [('warmup',cfg['warmup_batches']),('measured',cfg['stage_batches_per_trial'])]
                for i in range(count)]
    if [(r['trial'],r['seed'],r['phase'],r['iteration']) for r in samples] != expected:
        raise ValueError('Missing or reordered profile samples')
    index = {(r['seed'],r['phase'],r['iteration']):r for r in timed}
    for r in samples:
        output_equal(r, index[r['seed'],r['phase'],r['iteration']])
        if sum(s['name']=='vision' for s in r['spans']) != 1 or len(r['forward_calls']) != max(r['generated_token_counts']):
            raise ValueError('Unexpected model calls')
        assert_matches(r['stages'], stage_times(r['spans'], r['elapsed_ns']))
    summary = summarize_stages(samples)
    assert_matches(read(folder/'summary.json'), summary)
    return summary


def verify_run(root, prepared):
    validate_manifests(prepared)
    rec = read(root/'run.json')
    cfg = settings(rec['config']['stage'])
    if rec['status'] not in ('running','passed') or rec['test_set_inference'] or cfg != rec['config']:
        raise ValueError('Unexpected run state, test inference or configuration')
    if rec['validation_manifest_sha256'] != sha((prepared/'validation.csv').read_bytes()):
        raise ValueError('Validation split changed')
    data = read(root/'data-verification.json')
    if data['status'] != 'passed' or data['images_verified'] != 7200:
        raise ValueError('Missing dataset checks')
    checkpoint = read(root/'checkpoint-verification.json')
    if checkpoint['status'] != 'passed' or checkpoint['files'] != read(REFERENCE/'checkpoint-verification.json')['files']:
        raise ValueError('Wrong merged checkpoint')
    bc = baseline_config()
    rows = sorted(read_csv(prepared/'validation.csv'), key=lambda r:r['path'])
    plan = list(workers(cfg,bc))
    if rec['worker_order'] != [item[0] for item in plan]:
        raise ValueError('Workers missing or out of order')
    processor = read(REPO/'experiments/07-stage-profile/runs/13933296/stages/model-runtime.json')['processor']
    env_fields = ['hostname','gpu_uuid','slurm_job_id','packages','torch_cuda_build','torch_threads',
                  'matmul_allow_tf32','cudnn_allow_tf32','cudnn_benchmark']
    same_env = None
    timed = {v:[] for v in cfg['variants']}
    quality, predictions, stages = {}, {}, {}
    for worker,mode,expected in plan:
        variant = worker.split('-')[0]
        folder = root/worker
        result = read(folder/'run.json')
        if result['status'] != 'passed' or result['test_set_inference'] or result['mode'] != mode:
            raise ValueError(f'Invalid worker state: {worker}')
        profile = mode == 'stages'
        if result['inference_config' if profile else 'config'] != expected:
            raise ValueError(f'Unexpected inference setting: {worker}')
        env = read(folder/'environment.json')
        signature = {k:env[k] for k in env_fields}
        if not same_env:
            same_env = signature
        if (env['gpu']['name'] != bc['gpu'] or env['torch_threads'] != 4 or signature != same_env
                or str(env['slurm_job_id']) != rec['slurm_job_id']):
            raise ValueError('Hardware or environment mismatch')
        model = read(folder/'model-runtime.json')
        check_model(model, expected)
        actual = model['processor'] if profile else read(folder/'processor.json')
        assert_matches(actual, dict(processor,size={'longest_edge':expected['processor_longest_edge']}))
        if not profile:
            audit = read(folder/'input-audit.json')
            if (result['batch_size'] != cfg['batch_size'] or audit['status'] != 'passed'
                    or audit['images'] != 8 or not audit['exact_effective_token_and_pixel_match']):
                raise ValueError('Batch size or input audit mismatch')
        if mode == 'baseline':
            verify_timings(folder, expected, rows, mode)
            trial = cfg['seeds'].index(expected['benchmark']['baseline_seeds'][0])
            timed[variant].extend(dict(r,trial=trial) for r in lines(folder/'timings.jsonl'))
        elif mode == 'quality':
            pred = lines(folder/'predictions.jsonl')
            quality[variant] = verify_predictions(rows,pred,read(folder/'selected-images.json'),read(folder/'metrics.json'))
            predictions[variant] = pred
            if variant == 'combined':
                for r in pred:
                    if r['generated_token_ids'] != [expected['label_token_ids'][r['prediction']]]:
                        raise ValueError('Incorrect label-scoring token')
        else:
            profile_cfg = read(REPO/naming.config_path('step7'))
            for key in ('batch_size','seeds','warmup_batches','stage_batches_per_trial'):
                if result['config'][key] != profile_cfg[key]:
                    raise ValueError('Unexpected profile settings')
            stages[variant] = verify_stages(folder,timed[variant],cfg)
    if predictions['baseline'] != lines(REFERENCE/'quality/predictions.jsonl'):
        raise ValueError('Baseline did not reproduce the archived 579 predictions')
    for row, old in zip(timed['baseline'], lines(REFERENCE/'baseline/timings.jsonl'), strict=True):
        output_equal(row,old)
    timing = {k:summarize(v) for k,v in timed.items()}
    reference = read(REFERENCE/'quality/metrics.json')['macro_f1']
    comparisons = {}
    for v in cfg['variants'][1:]:
        for a,b in zip(timed['baseline'],timed[v],strict=True):
            if any(a[k] != b[k] for k in ('seed','phase','iteration','paths','images')):
                raise ValueError('Different timing workloads')
        comparisons[v] = comparison(timing['baseline'],timing[v],reference,quality['baseline'],quality[v],cfg)
        comparisons[v]['speedup_by_seed'] = [
            a['mean_batch_ms']/b['mean_batch_ms'] for a,b in zip(timing['baseline']['trials'],timing[v]['trials'],strict=True)]
    if 'combined' in timing:
        comparisons['decode_only'] = comparison(timing['image1024'],timing['combined'],reference,
                                                 quality['image1024'],quality['combined'],cfg)
        comparisons['decode_only']['matching_labels'] = sum(
            a['prediction']==b['prediction'] for a,b in zip(predictions['image1024'],predictions['combined'],strict=True))
    return dict(status='passed',stage=cfg['stage'],test_set_inference=False,hostname=same_env['hostname'],
                gpu_uuid=same_env['gpu_uuid'],slurm_job_id=rec['slurm_job_id'],timing=timing,quality=quality,
                stages=stages,comparisons=comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    args = parser.parse_args()
    result = verify_run(args.run_dir,args.prepared)
    assert_matches(read(args.run_dir/'summary.json'),result)
    print(json.dumps(result['comparisons'],indent=2))
