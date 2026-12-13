"""Build the team's W&B results report from the logged runs.

Needs wandb-workspaces (not in the cluster pins; tested with 0.4.14):

    python -m pip install wandb-workspaces==0.4.14

Run from the repository root with W&B authenticated:

    WANDB_BASE_URL=https://api.forge.coreweave.com python -m mri_vlm.reporting.wandb_report --save

Without --save it only prints the report outline. Pass --report-url to
replace an existing report instead of creating a new one. New optimization
variants appear automatically when their runs use one of VARIANT_JOB_TYPES
and log `<variant>/<metric>` summary keys, as the image-size run does; add a
row to PAIRS for its side-by-side panels.
"""
import argparse

ENTITY = 'coms6998-team32-fall2026'
PROJECT = 'brain-mri-vlm'
TITLE = 'Brain MRI VLM: inference results'

# Paired experiments: (job type, heading, reference prefix, variant prefix, short names, extra scalars).
# Each run logs `<prefix>/<metric>` for both sides plus speedup and macro_f1_change.
PAIRS = [
    ('image-size', 'Image budget: 2,048 px vs 1,024 px', 'baseline', 'image1024',
     ('2,048 px', '1,024 px'), []),
    ('label-scoring', 'Decode: generate vs label scoring, both at 1,024 px', 'generate', 'label_scoring',
     ('generate', 'label scoring'), [('Images where label scoring differs from generate', 'label_disagreement'),
                                     ('Images whose top token is not a label', 'top_token_not_label')]),
]
PROFILE_JOB_TYPES = ['stage-profile-evidence']
# Job types reserved for the remaining techniques; panels stay empty until runs exist.
VARIANT_JOB_TYPES = ['image-size', 'parallel-preprocessing', 'quantization', 'label-scoring']

STAGES = ['preprocessing', 'transfer', 'vision', 'prefill', 'decode', 'other']
PAIRED_METRICS = ['mean_batch_ms', 'p95_batch_ms', 'throughput_images_s',
                  'peak_allocated_bytes', 'macro_f1']


def job_filter(job_types):
    quoted = ', '.join(f"'{j}'" for j in job_types)
    return f"Metric('JobType') in [{quoted}]"


def runset(wr, name, job_types):
    return wr.Runset(entity=ENTITY, project=PROJECT, name=name, filters=job_filter(job_types))


def paired_section(wr, job_type, heading, ref, var, names, extras):
    a, b = names
    return [
        wr.H3(text=heading),
        wr.PanelGrid(
            runsets=[runset(wr, heading, [job_type])],
            panels=[
                wr.BarPlot(title=f'{m}: {a} vs {b}', metrics=[f'{ref}/{m}', f'{var}/{m}'], orientation='h')
                for m in PAIRED_METRICS
            ] + [
                wr.BarPlot(title=f'Stage time per batch (ms): {a} vs {b}',
                           metrics=[f'{v}/stage_ms/{s}' for s in STAGES for v in (ref, var)], orientation='h'),
                wr.ScalarChart(title='Speedup (x)', metric='speedup'),
                wr.ScalarChart(title='Macro-F1 change', metric='macro_f1_change'),
            ] + [wr.ScalarChart(title=title, metric=key) for title, key in extras]),
    ]


def build(wr):
    blocks = [
        wr.MarkdownBlock(text=(
            'Merged FP16 LoRA SmolVLM-500M on one RTX A6000, batch 4, 4 CPU threads. '
            'Timing: 10 warm-up batches, then 3 trials x 50 measured batches, with the '
            'baseline and its variant in the same allocation. Quality gate: validation '
            'macro-F1 within 0.02 of the baseline and zero invalid outputs. '
            'Panels read the logged runs, so new runs update them.')),
        wr.H2(text='Quality from zero-shot to the FP16 baseline'),
        wr.PanelGrid(
            runsets=[runset(wr, 'Zero-shot and baseline', ['zero-shot', 'baseline-benchmark'])],
            panels=[wr.BarPlot(title='Validation macro-F1: zero-shot vs FP16 baseline (batch 4)',
                               metrics=['macro_f1'], orientation='h')]),
        wr.PanelGrid(
            runsets=[runset(wr, 'LoRA fine-tune', ['lora-finetune'])],
            panels=[
                wr.ScalarChart(title='Merged FP16 validation macro-F1 (batch 1)',
                               metric='merged_macro_f1'),
                wr.LinePlot(title='LoRA training loss', x='train/step', y=['train/loss']),
                wr.LinePlot(title='LoRA validation macro-F1 by epoch', x='epoch',
                            y=['validation/macro_f1']),
            ]),
        wr.H2(text='Where the baseline spends its time'),
        wr.PanelGrid(
            runsets=[runset(wr, 'Stage profile', PROFILE_JOB_TYPES)],
            panels=[
                wr.BarPlot(title='Baseline stage time per batch (ms)',
                           metrics=[f'stage_ms/{s}' for s in STAGES], orientation='h'),
                wr.BarPlot(title='Baseline stage share of batch time',
                           metrics=[f'stage_fraction/{s}' for s in STAGES], orientation='h'),
            ]),
        wr.H2(text='Each optimization against its reference'),
    ]
    for pair in PAIRS:
        blocks += paired_section(wr, *pair)
    blocks += [
        wr.H2(text='All optimization runs'),
        wr.PanelGrid(runsets=[runset(wr, 'Variants', VARIANT_JOB_TYPES)],
                     panels=[wr.RunComparer(diff_only='split')]),
    ]
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--save', action='store_true', help='create or update the report in W&B')
    parser.add_argument('--report-url', help='existing report to replace')
    args = parser.parse_args()
    import wandb_workspaces.reports.v2 as wr
    blocks = build(wr)
    if args.report_url:
        report = wr.Report.from_url(args.report_url)
        report.blocks = blocks
    else:
        report = wr.Report(entity=ENTITY, project=PROJECT, title=TITLE, width='fixed',
                           description='Baseline, profile and optimization comparisons', blocks=blocks)
    if not args.save:
        for block in blocks:
            print(type(block).__name__, getattr(block, 'text', '')[:70])
        return
    report.save()
    print(report.url)


if __name__ == '__main__':
    main()
