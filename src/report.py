"""Build report tables from archived batch timings and per-image predictions."""

import csv
import json
from pathlib import Path

from mri_vlm.common import REPO, assert_matches
from mri_vlm.experiments.resnet18.benchmark import CONFIG as RESNET_CONFIG, check_timings
from mri_vlm.inference.evaluate import LABELS, score_predictions
from mri_vlm.inference.stage_timing import PRIMARY, summarize_stages
from mri_vlm.inference.workload import summarize


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def table(path, header, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def split_table(out, test):
    split = read(REPO / 'configs/split-summary.json')
    verified = read(test / 'data-verification.json')
    assert_matches(split['output_sha256'], verified['output_sha256'], 'split manifests')
    names = ['train', 'validation', 'test', 'excluded']
    counts = split['counts']
    rows = [[label, *(counts[name][label] for name in names)] for label in LABELS]
    totals = {name: sum(counts[name].values()) for name in names}
    assert_matches(totals, verified['counts'], 'split sizes')
    table(out / 'splits.csv', ['class', *names], [*rows, ['total', *totals.values()]])


def benchmark(run):
    config = read(run / 'run.json')['config']
    timing, stages, quality = {}, {}, {}
    for variant in config['variants']:
        # Each worker numbers its own trial zero. Restore the seed order before pooling.
        batches = []
        for trial, seed in enumerate(config['seeds']):
            rows = records(run / f'{variant}-seed{seed}' / 'timings.jsonl')
            batches.extend(dict(row, trial=trial) for row in rows)
        timing[variant] = summarize(batches)
        stages[variant] = summarize_stages(records(run / f'{variant}-stages' / 'samples.jsonl'))
        quality[variant] = score_predictions(records(run / f'{variant}-quality' / 'predictions.jsonl'))

    saved = read(run / 'summary.json')
    for key, result in [('timing', timing), ('stages', stages), ('quality', quality)]:
        assert_matches(result, saved[key], f'{run.name}/{key}')
    return timing, stages, quality


def resnet_timing(runs):
    run = runs['resnet18_benchmark']
    saved = read(run / 'summary.json')
    training = read(runs['resnet18'] / 'run.json')
    assert_matches(saved['config'], RESNET_CONFIG, 'ResNet protocol')
    assert_matches(saved['weights_sha256'], training['weights_sha256'], 'ResNet weights')
    assert_matches(saved['selected_epoch'], training['selected_epoch'], 'ResNet epoch')
    assert_matches(saved['image_size'], training['config']['image_size'], 'ResNet image size')
    env = read(run / 'environment.json')
    assert_matches(saved['gpu'], env['gpu']['name'], 'ResNet GPU')
    assert_matches(env['slurm_job_id'], run.name, 'ResNet job')
    assert_matches(saved['validation_manifest_sha256'], training['manifests']['validation'], 'ResNet split')
    if saved['test_set_inference'] or saved['slurm_job_id'] != run.name:
        raise ValueError('Expected a validation-only ResNet run with the configured Slurm ID')
    timing = check_timings(records(run / 'timings.jsonl'))
    assert_matches(timing, saved['timing'], 'ResNet timing')
    return timing, training['metrics']['macro_f1']


def benchmark_tables(out, runs):
    times, seeds, profiles = [], [], []
    results = {}
    seed_order = read(runs['combined'] / 'run.json')['config']['seeds']
    for name in ('combined', 'quantization'):
        run = runs[name]
        assert_matches(read(run / 'run.json')['config']['seeds'], seed_order, 'seed order')
        timing, stages, quality = results[name] = benchmark(run)
        baseline = timing['baseline']['mean_batch_ms']
        for variant, row in timing.items():
            key = [run.name, variant]
            times.append([*key, row['mean_batch_ms'], row['p50_batch_ms'], row['p95_batch_ms'],
                          row['throughput_images_s'], row['peak_allocated_bytes'] / 2**30,
                          baseline / row['mean_batch_ms'], quality[variant]['macro_f1']])
            seeds.append([*key, *(trial['mean_batch_ms'] for trial in row['trials'])])
            profile = stages[variant]
            means = [profile['stages'][stage]['mean_ms'] for stage in PRIMARY + ['other']]
            profiles.append([*key, *means, profile['mean_batch_ms']])

    # This separate GPU allocation has no same-job SmolVLM control.
    row, macro_f1 = resnet_timing(runs)
    key = [runs['resnet18_benchmark'].name, 'resnet18']
    peak = row['peak_allocated_bytes'] / 2**30
    times.append([*key, row['mean_batch_ms'], row['p50_batch_ms'], row['p95_batch_ms'],
                  row['throughput_images_s'], peak, None, macro_f1])
    seeds.append([*key, *(trial['mean_batch_ms'] for trial in row['trials'])])
    print(f"ResNet-18: {row['mean_batch_ms']:.2f} ms/batch, {row['throughput_images_s']:.2f} images/s, "
          f"{peak:.3f} GiB peak allocated")

    header = ['job', 'variant']
    table(out / 'timing.csv', [*header, 'mean_ms', 'p50_ms', 'p95_ms', 'images_s',
                               'peak_GiB', 'speedup', 'validation_macro_f1'], times)
    table(out / 'seeds.csv', [*header, *seed_order], seeds)
    table(out / 'stages.csv', [*header, *PRIMARY, 'residual', 'total_ms'], profiles)
    _, _, quant = results['quantization']
    by_class = []
    for i, label in enumerate(LABELS):
        support = quant['baseline']['per_class'][label]['support']
        correct = [metrics['confusion_matrix']['counts'][i][i] for metrics in quant.values()]
        by_class.append([label, support, *correct])
    table(out / 'quantization.csv', ['class', 'images', *quant], by_class)
    return results['combined']


def quality_tables(out, runs, validation, examples):
    validation = validation.copy()
    validation['zero_shot'] = score_predictions(records(runs['zero_shot'] / 'fp16/predictions.jsonl'))
    validation['resnet18'] = score_predictions(records(runs['resnet18'] / 'predictions.jsonl'))
    assert_matches(validation['zero_shot'], read(runs['zero_shot'] / 'fp16/metrics.json'), 'zero shot')
    assert_matches(validation['resnet18'], read(runs['resnet18'] / 'run.json')['metrics'], 'ResNet')
    test = runs['test']
    plan = read(test / 'frozen.json')['plan']
    predictions, metrics, scores, recall = {}, {}, [], []
    for model in ('zero_shot', 'baseline', 'image1024', 'combined', 'resnet18'):
        rows = records(test / model / 'predictions.jsonl')
        predictions[model] = {r['path']: r['prediction'] for r in rows}
        result = metrics[model] = score_predictions(rows)
        correct = sum(row['prediction'] == row['true_label'] for row in rows)
        scores.append([model, validation[model]['macro_f1'], result['macro_f1'], correct,
                       100 * correct / len(rows), result['invalid_count']])
        recall.append([model, *(100 * result['per_class'][label]['recall'] for label in LABELS)])

    assert_matches(metrics, read(test / 'summary.json')['quality'], 'test scores')
    assert_matches(predictions['combined'], predictions['image1024'], 'test label agreement')
    table(out / 'quality.csv', ['model', 'validation_macro_f1', 'test_macro_f1', 'correct',
                                'accuracy_pct', 'invalid'], scores)
    table(out / 'recall.csv', ['model', *LABELS], recall)
    table(out / 'examples.csv', ['image', 'true_label', 'baseline', 'combined'],
          [[path, Path(path).parent.name, predictions['baseline'][path], predictions['combined'][path]]
           for path in examples])
    return metrics, plan['protocol']


def reproduce(out):
    config = read(REPO / 'configs/report.json')
    runs = {name: REPO / 'experiments' / path for name, path in config['runs'].items()}
    out.mkdir(parents=True, exist_ok=True)
    split_table(out, runs['test'])
    timing, stages, validation = benchmark_tables(out, runs)
    profile = summarize_stages(records(runs['profile'] / 'stages/samples.jsonl'))
    saved = read(runs['profile'].parents[1] / 'summary.json')
    assert_matches(profile, saved['stage_profile'], 'baseline profile')
    table(out / 'profile.csv', ['stage', 'mean_ms', 'fraction'],
          [[key, stage['mean_ms'], stage['fraction']] for key, stage in profile['stages'].items()])
    test, protocol = quality_tables(out, runs, validation, config['examples'])
    jobs = [[name, path.name] for name, path in runs.items()]
    for name, path in [('recovery', runs['profile']), ('freeze', runs['test'])]:
        with (path / f'{name}-accounting.tsv').open() as stream:
            jobs.append([name, next(csv.DictReader(stream, delimiter='|'))['JobIDRaw']])
    table(out / 'runs.csv', ['experiment', 'run_id'], jobs)

    base = timing['baseline']['mean_batch_ms']
    fast = timing['combined']['mean_batch_ms']
    print(f'Mean batch time {base:.2f} → {fast:.2f} ms ({base / fast:.2f}× speedup)')
    before, after = test['baseline']['macro_f1'], test['combined']['macro_f1']
    passed = (before - after <= protocol['quality_max_macro_f1_drop']
              and test['combined']['invalid_count'] <= protocol['quality_max_invalid_count'])
    print(f"Test macro-F1 {before:.4f} → {after:.4f} ({after - before:+.4f}), "
          f"quality gate {'passed' if passed else 'failed'}")
    return config, runs, stages
