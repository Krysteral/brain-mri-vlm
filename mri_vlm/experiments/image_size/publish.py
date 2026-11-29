#!/usr/bin/env python3
"""Verify and publish the image-size comparison results."""
import argparse
import csv
import json
from pathlib import Path

from mri_vlm import naming
from mri_vlm.common import assert_matches, passed_tests, PREPARED, verify_run_artifact
from mri_vlm.experiments.image_size.run import remote_metrics
from mri_vlm.experiments.image_size.verify import verify_run


def main():
    import wandb
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args=parser.parse_args(); root=args.run_dir.resolve()
    report=verify_run(root,args.prepared)
    record=json.loads((root/'run.json').read_text()); cfg=record['config']
    with (root/'slurm-accounting.tsv').open() as stream:
        job=next(r for r in csv.DictReader(stream,delimiter='|') if r['JobIDRaw']==root.name)
    if job['State']!='COMPLETED' or job['ExitCode']!='0:0':
        raise ValueError('GPU job did not complete')
    tests_passed=passed_tests(root/'tests.txt')
    api=wandb.Api(); project=f'{cfg["wandb_entity"]}/{cfg["wandb_project"]}'
    remote=api.run(f'{project}/{record["wandb_run_id"]}')
    if remote.state != 'finished':
        raise ValueError('W&B image-size comparison has not finished')
    for key,value in cfg.items():
        assert_matches(remote.config[key],value,f'config/{key}')
    expected=remote_metrics(report)
    for key,value in expected.items():
        assert_matches(remote.summary[key],value,f'remote/{key}')
    name = naming.artifact('step8', root.name, 'evidence')
    artifact, count = verify_run_artifact(remote, root, name)
    verification=dict(status='passed',run_state=remote.state,config_and_metrics_match=True,
                      artifact_name=artifact.name,artifact_digest=artifact.digest,downloaded_files_verified=count)
    (root/'wandb-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (root/'independent-verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    with wandb.init(entity=cfg['wandb_entity'],project=cfg['wandb_project'],name=naming.run_name('step8','evidence',root.name),
                    group=naming.group('step8',root.name),job_type=f'{naming.slug("step8")}-evidence',config=cfg,
                    tags=[naming.slug('step8'),'evidence'],
                    settings=wandb.Settings(disable_git=True,disable_code=True)) as run:
        run.use_artifact(f'{project}/{artifact.name}')
        bundle=wandb.Artifact(naming.artifact('step8',root.name,'archive'),type='runtime-checkpoint')
        bundle.add_dir(str(root),name=f'runs/{root.name}')
        run.log_artifact(bundle).wait()
        run.summary.update(dict(expected,status='verified',unit_tests_passed=tests_passed))
        receipt=dict(wandb_run_id=run.id,wandb_url=run.url,artifact_name=bundle.name,artifact_digest=bundle.digest,
                     benchmark_run_url=record['wandb_url'])
    (root/'evidence-upload.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f"Published image-size comparison results: {receipt['wandb_url']}")


if __name__=='__main__':
    main()
