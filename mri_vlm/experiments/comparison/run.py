"""Run timing, full validation and diagnostic profiling in isolated worker processes."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO, sha
from mri_vlm.experiments.baseline_benchmark.run import verify_checkpoint
from mri_vlm.experiments.comparison.settings import VARIANTS, baseline_config, read, settings, workers
from mri_vlm.experiments.comparison.verify import verify_run
from mri_vlm.inference.evaluate import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {naming.slug(key): key for key in VARIANTS}
    parser.add_argument('--stage', type=lambda value: naming.SLUGS.get(value, value),
                        choices=stages, required=True,
                        help='Compare weight precision or combine image resizing with label scoring')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    cfg, bc = settings(stages[args.stage]), baseline_config()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_CPUS_PER_TASK') != '4':
        raise RuntimeError('Use the four-CPU A6000 Slurm launcher')
    (root/'configs').mkdir()
    (root/'worker-logs').mkdir()
    write_json(root/'checkpoint-verification.json', verify_checkpoint(args.checkpoint, REPO/bc['reference_run']))
    rec = dict(status='running', config=cfg, started_utc=datetime.now(timezone.utc).isoformat(),
               slurm_job_id=os.environ['SLURM_JOB_ID'], test_set_inference=False, worker_order=[],
               validation_manifest_sha256=sha((args.prepared/'validation.csv').read_bytes()))
    try:
        for name, mode, config in workers(cfg,bc):
            profile = mode == 'stages'
            if profile:
                config = read(REPO/naming.config_path('step7'))
                config['baseline_config'] = str(root/'configs'/name.replace('-stages','-quality.json'))
                config['performance_boundary'] = 'Profile diagnostics only. Use uninstrumented timings for speedups.'
            path = root/'configs'/f'{name}.json'
            write_json(path,config)
            module = 'stage_profiler' if profile else 'benchmark'
            command = [sys.executable,'-u','-m',f'mri_vlm.inference.{module}',
                       '--mode',mode,'--config',str(path),'--source',str(args.source.resolve()),
                       '--checkpoint',str(args.checkpoint.resolve()),'--prepared',str(args.prepared.resolve()),
                       '--output',str(root/name)]
            if not profile:
                command += ['--batch-size',str(cfg['batch_size'])]
            rec['worker_order'].append(name)
            write_json(root/'run.json',rec)
            print('Starting',name,flush=True)
            with (root/'worker-logs'/f'{name}.log').open('x') as log:
                subprocess.run(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
        report = verify_run(root,args.prepared)
        write_json(root/'summary.json',report)
        rec.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(root/'run.json',rec)
        print(f"Saved {args.stage} benchmark results to {root / 'summary.json'}")
    except Exception:
        rec.update(status='failed',error=traceback.format_exc())
        write_json(root/'run.json',rec)
        raise


if __name__ == '__main__':
    main()
