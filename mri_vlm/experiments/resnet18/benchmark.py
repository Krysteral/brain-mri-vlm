"""Time the selected ResNet-18 on the exact validation batches used for SmolVLM."""
import argparse
import json
import os
from pathlib import Path
import time

from mri_vlm.common import PREPARED, REPO, assert_matches, read_csv, sha
from mri_vlm.experiments.comparison.settings import baseline_config, read, settings
from mri_vlm.experiments.resnet18.run import Scans, model_for
from mri_vlm.experiments.resnet18.verify import verify_run
from mri_vlm.inference.benchmark import telemetry
from mri_vlm.inference.evaluate import LABELS, runtime_snapshot, write_json
from mri_vlm.inference.workload import summarize

ROOT = REPO / 'experiments/14-resnet18-benchmark'
CONFIG = read(ROOT / 'config.json')
TRAINING = REPO / 'experiments' / CONFIG['training_run']
REFERENCE = REPO / 'experiments' / CONFIG['workload_run']


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def schedule():
    """Replay the archived order, including the restart after each warm-up."""
    cfg = settings('step12')
    for trial, seed in enumerate(cfg['seeds']):
        batches = records(REFERENCE / f'baseline-seed{seed}/timings.jsonl')
        expected = [(phase, i) for phase in ('warmup', 'measured')
                    for i in range(cfg[phase + '_batches'])]
        for batch, (phase, i) in zip(batches, expected, strict=True):
            paths = batch['paths']
            if ((batch['phase'], batch['iteration'], batch['seed']) != (phase, i, seed)
                    or len(paths) != cfg['batch_size']):
                raise ValueError('Unexpected SmolVLM batch order or size')
            yield dict(trial=trial, seed=seed, phase=phase, iteration=i,
                       images=len(paths), paths=paths)


def check_timings(samples):
    """Rebuild the summary without CUDA, model weights or the source images."""
    reference = {r['path']: r['prediction'] for r in records(TRAINING / 'predictions.jsonl')}
    for row, expected in zip(samples, schedule(), strict=True):
        assert_matches({key: row[key] for key in expected}, expected, 'workload')
        assert_matches(row['predictions'], [reference[p] for p in row['paths']], 'ResNet labels')
        if not (row['elapsed_ns'] > 0 and 0 < row['peak_allocated_bytes'] <= row['peak_reserved_bytes']):
            raise ValueError('Invalid timing or memory sample')
    return summarize(samples)


def classify(model, scans, indices, device):
    import torch
    images = torch.stack([scans[i][0] for i in indices])
    logits = model(images.to(device))
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite ResNet logits')
    return [LABELS[i] for i in logits.argmax(1).tolist()]


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_CPUS_PER_TASK') != '4'
            or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != baseline_config()['gpu']):
        raise RuntimeError('Use the four-CPU RTX A6000 Slurm launcher')

    training = verify_run(TRAINING, args.prepared, args.weights)
    rows = read_csv(args.prepared / 'validation.csv')
    index = {row['path']: i for i, row in enumerate(rows)}
    batches = list(schedule())
    indices = [[index[p] for p in batch['paths']] for batch in batches]
    size = training['config']['image_size']
    scans = Scans(rows, args.source, size)
    torch.set_num_threads(4)
    env = runtime_snapshot(torch)
    env.update(torch_threads=torch.get_num_threads(), cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
               matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
               gpu_uuid=str(getattr(torch.cuda.get_device_properties(0), 'uuid', 'unavailable')))
    out = args.output
    write_json(out / 'environment.json', env)
    (out / 'gpu-before.csv').write_text(telemetry() + '\n')
    model = model_for('cpu')
    model.load_state_dict(torch.load(args.weights, weights_only=True, map_location='cpu'))
    model.eval().to('cuda')
    if CONFIG['precision'] != 'float32' or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Expected the original FP32 classifier')

    with torch.inference_mode(), (out / 'timings.jsonl').open('x') as stream:
        for batch, selection in zip(batches, indices, strict=True):
            if batch['phase'] == 'warmup' and batch['iteration'] == 0:
                torch.manual_seed(batch['seed'])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter_ns()
            predictions = classify(model, scans, selection, 'cuda')
            torch.cuda.synchronize()
            elapsed = time.perf_counter_ns() - start
            sample = dict(batch, elapsed_ns=elapsed, predictions=predictions,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            stream.write(json.dumps(sample) + '\n')

    (out / 'gpu-after.csv').write_text(telemetry() + '\n')
    timing = check_timings(records(out / 'timings.jsonl'))
    summary = dict(config=CONFIG, timing=timing, image_size=size, test_set_inference=False,
                   validation_manifest_sha256=sha((args.prepared / 'validation.csv').read_bytes()),
                   weights_sha256=training['weights_sha256'], selected_epoch=training['selected_epoch'],
                   slurm_job_id=env['slurm_job_id'], hostname=env['hostname'], gpu=env['gpu']['name'])
    write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
