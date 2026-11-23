#!/usr/bin/env python3
"""Verify and publish the baseline benchmark results."""
import argparse
import csv
import json
from pathlib import Path
import re
import tempfile

from verify_data import REPO, sha
from verify_zero_shot import assert_matches
from verify_baseline_benchmark import verify_run


def main():
    import wandb
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=REPO/'data/prepared-v3-conservative-patients')
    args=parser.parse_args(); root=args.run_dir.resolve()
    report=verify_run(root,args.prepared)
    record=json.loads((root/'run.json').read_text()); cfg=record['config']
    with (root/'slurm-accounting.tsv').open() as stream:
        job=next(r for r in csv.DictReader(stream,delimiter='|') if r['JobIDRaw']==root.name)
    if job['State']!='COMPLETED' or job['ExitCode']!='0:0':
        raise ValueError('GPU job did not complete')
    tests=(root/'tests.txt').read_text(); count=re.search(r'Ran (\d+) tests',tests)
    if not count or not tests.rstrip().endswith('OK'):
        raise ValueError('Unit tests did not pass')
    api=wandb.Api(); project=f'{cfg["wandb_entity"]}/{cfg["wandb_project"]}'
    remote=api.run(f'{project}/{record["wandb_run_id"]}')
    if remote.state!='finished' or remote.summary['status']!='passed':
        raise ValueError('W&B baseline benchmark did not finish successfully')
    for key,value in cfg.items():
        assert_matches(remote.config[key],value,f'config/{key}')
    expected=dict(selected_batch_size=record['selected_batch_size'],macro_f1=report['quality_metrics']['macro_f1'],
                  accuracy=report['quality_metrics']['accuracy'],invalid_count=report['quality_metrics']['invalid_count'],
                  **{k:report['baseline'][k] for k in ['mean_batch_ms','p50_batch_ms','p95_batch_ms','mean_amortized_image_ms',
                                                     'throughput_images_s','peak_allocated_bytes','peak_reserved_bytes']})
    expected.update({f'recall/{label}':v['recall'] for label,v in report['quality_metrics']['per_class'].items()})
    for key,value in expected.items():
        assert_matches(remote.summary[key],value,f'remote/{key}')
    artifacts=[a for a in remote.logged_artifacts() if a.type=='runtime-evidence' and a.name.split(':')[0]==f'step6-{root.name}-baseline']
    if len(artifacts)!=1:
        raise ValueError('Expected one baseline benchmark artifact')
    artifact=artifacts[0]
    hashes=json.loads((root/'artifact-files.json').read_text())
    hashes['artifact-files.json']=sha((root/'artifact-files.json').read_bytes())
    with tempfile.TemporaryDirectory(prefix='step6-verify-') as temporary:
        restored=Path(artifact.download(root=temporary))
        actual={str(p.relative_to(restored)):sha(p.read_bytes()) for p in restored.rglob('*') if p.is_file()}
        if actual!=hashes:
            raise ValueError(f'File checksums differ for {artifact.name}')
    verification=dict(status='passed',run_state=remote.state,config_and_metrics_match=True,
                      artifact_name=artifact.name,artifact_digest=artifact.digest,downloaded_files_verified=len(hashes))
    (root/'wandb-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (root/'independent-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    with wandb.init(entity=cfg['wandb_entity'],project=cfg['wandb_project'],name=f'baseline-benchmark-{root.name}-evidence',
                    group=f'baseline-benchmark-{root.name}',job_type='baseline-benchmark-evidence',config=cfg,tags=['baseline-benchmark','evidence'],
                    settings=wandb.Settings(disable_git=True,disable_code=True)) as run:
        run.use_artifact(f'{project}/{artifact.name}')
        bundle=wandb.Artifact(f'step6-checkpoint-{root.name}',type='runtime-checkpoint')
        bundle.add_dir(str(root),name=f'runs/{root.name}')
        run.log_artifact(bundle).wait()
        run.summary.update(dict(status='verified',unit_tests_passed=int(count.group(1)),**expected))
        receipt=dict(wandb_run_id=run.id,wandb_url=run.url,artifact_name=bundle.name,artifact_digest=bundle.digest,
                     benchmark_run_url=record['wandb_url'])
    (root/'evidence-upload.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f"Published baseline benchmark results: {receipt['wandb_url']}")


if __name__=='__main__':
    main()
