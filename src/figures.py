"""Recreate the profiler timeline and matched stage plot from the recorded runs."""

import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from mri_vlm.common import REPO, assert_matches
from mri_vlm.inference.stage_timing import PRIMARY, trace_summary
from src.report import read, table

NAVY = '#173650'
TEAL = '#167c89'
ORANGE = '#ac5925'


def stage_plot(out, profiles):
    fig, ax = plt.subplots(figsize=(3.54, 2.18), layout='constrained')
    y = [4, 3, 2, 1, 0]
    for key, offset, color, label in [('baseline', .198, NAVY, '2,048 px, greedy'),
                                      ('combined', -.198, TEAL, '1,024 px, scores')]:
        means = [profiles[key]['stages'][stage]['mean_ms'] for stage in PRIMARY]
        bars = ax.barh([v + offset for v in y], means, height=.32, color=color, label=label)
        ax.bar_label(bars, fmt=lambda x: f'{x:,.1f}', padding=3, fontsize=8.2)
    ax.set(yticks=y, yticklabels=['Preprocessing', 'Transfer', 'Vision encoder', 'Prefill', 'Decoding'],
           xticks=[0, 250, 500, 750, 1000], xticklabels=['0', '250', '500', '750', '1,000'],
           xlim=(0, 1280), xlabel='Mean time per batch (ms)')
    ax.grid(axis='x', color='#dae1e5', lw=.4)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.3, .98), fontsize=8.6,
              frameon=False, handlelength=1.1, columnspacing=1)
    fig.savefig(out / 'stage-times.pdf', bbox_inches='tight', pad_inches=.015)
    plt.close(fig)


def timeline(out, events):
    batches = [e for e in events if e.get('cat') == 'user_annotation' and e['name'] == 'mri/batch']
    start = batches[0]['ts']
    fig, ax = plt.subplots(figsize=(7.12, 2.04), layout='constrained')
    lanes = [('Preprocessing', 'mri/preprocessing'), ('Host to GPU', 'mri/transfer'),
             ('First forward', 'mri/first_forward'), ('Decode', 'mri/decode'), ('GPU activity', 'gpu')]
    for i, (_, lane) in enumerate(lanes):
        gpu = lane == 'gpu'
        if gpu:
            selected = [e for e in events if e.get('cat') in ('gpu_memcpy', 'gpu_memset', 'kernel')]
        else:
            selected = [e for e in events if e.get('cat') == 'user_annotation' and e['name'] == lane]
        spans = [((e['ts'] - start) / 1000, e['dur'] / 1000) for e in selected if 'dur' in e]
        ax.broken_barh(spans, (4 - i - .32, .64), facecolors=ORANGE if gpu else NAVY,
                       linewidth=0, rasterized=gpu)
    ax.axvline((batches[1]['ts'] - start) / 1000, color='#515963', ls='--', lw=.85)
    ax.set(yticks=range(4, -1, -1), yticklabels=[name for name, _ in lanes],
           xlim=(0, 4000), xticks=range(0, 4001, 500), xlabel='Elapsed time (ms)', ylim=(-.5, 4.5))
    ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='x', color='#dadfe4', lw=.55)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=NAVY, label='CPU annotations'),
                       Patch(facecolor=ORANGE, label='GPU events')],
              loc='lower center', bbox_to_anchor=(.48, 1), frameon=False, ncol=2,
              handlelength=1.15, columnspacing=1.8)
    fig.savefig(out / 'trace.pdf', dpi=330, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def trace_plot(out, run, selected_seed):
    rows = []
    for seed in read(run.parents[1] / 'config.json')['seeds']:
        with gzip.open(run / f'traces/trace-{seed}.json.gz') as stream:
            trace = json.load(stream)
        stats = trace_summary(trace)
        rows.append([seed, stats['gpu_activity_busy_us'], stats['batch_window_us']])
        if seed == selected_seed:
            timeline(out, trace['traceEvents'])
        del trace
    activity = sum(row[1] for row in rows) / sum(row[2] for row in rows)
    assert_matches(activity, read(run / 'recovered-verification.json')['trace_gpu_activity_fraction'])
    table(out / 'trace.csv', ['seed', 'gpu_active_us', 'batch_window_us'], rows)
    print(f'GPU activity across the three traces {activity:.2%}')


def extract_examples(out, examples):
    # The slides embed the two original JPEGs. Match their frozen test-manifest hashes.
    with zipfile.ZipFile(REPO / 'deliverables/Team32_HPML_Final_Presentation.pptx') as slides:
        media = {hashlib.sha256(slides.read(name)).hexdigest(): name
                 for name in slides.namelist() if name.startswith('ppt/media/')}
        for path, digest in examples.items():
            (out / Path(path).name).write_bytes(slides.read(media[digest]))


def render(out, config, runs, stages):
    with mpl.rc_context({'font.family': 'STIXGeneral', 'font.size': 9.5, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False,
                         'xtick.major.size': 0, 'ytick.major.size': 0}):
        stage_plot(out, stages)
        trace_plot(out, runs['profile'], config['trace_seed'])
    extract_examples(out, config['examples'])
