"""Publish verified experiment results separately from GPU measurement."""
import argparse
import json
from pathlib import Path
import tempfile

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO, assert_matches, sha
from mri_vlm.experiments.comparison.settings import baseline_config, read
from mri_vlm.experiments.comparison.verify import verify_run
from mri_vlm.experiments.resnet18.verify import verify_run as verify_resnet
from mri_vlm.experiments.final_evaluation.verify import report as test_report
from mri_vlm.inference.evaluate import write_json


def metrics(report):
    values = {}
    for name, quality in report['quality'].items():
        for key in ('accuracy','macro_f1','invalid_count'):
            values[f'{name}/{key}'] = quality[key]
        for label, details in quality['per_class'].items():
            values[f'{name}/recall/{label}'] = details['recall']
        if 'timing' in report:
            for k,v in report['timing'][name].items():
                if isinstance(v,(int,float)):
                    values[f'{name}/{k}'] = v
            for stage,item in report['stages'][name]['stages'].items():
                values[f'{name}/stage_ms/{stage}'] = item['mean_ms']
    for name,comp in report.get('comparisons',{}).items():
        for key,value in comp.items():
            if isinstance(value,(float,int)):
                values[f'{name}/{key}'] = value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    parser.add_argument('--resnet',type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    stage = next(s for s in ('step10','step11','step12','step13') if root.parent == REPO/naming.folder(s)/'runs')
    receipt = root/'wandb-verification.json'
    if receipt.exists():
        raise FileExistsError(receipt)
    if stage == 'step11':
        if not args.resnet:
            parser.error('--resnet is required to verify the selected weights')
        rec = verify_resnet(root,args.prepared,args.resnet)
        cfg = dict(rec['config'], device=rec['device'], selected_epoch=rec['selected_epoch'])
        report = dict(quality={'resnet18':rec['metrics']})
    else:
        if stage == 'step13':
            report = test_report(root,args.prepared)
            cfg = read(root/'frozen.json')['plan']
        else:
            rec = read(root/'run.json')
            if rec['status'] != 'passed' or rec['config']['stage'] != stage:
                raise ValueError('Incomplete or unexpected experiment')
            report = verify_run(root,args.prepared)
            cfg = dict(rec['config'],baseline=baseline_config(),gpu_uuid=report['gpu_uuid'])
        assert_matches(read(root/'summary.json'),report)
    hashes = {str(p.relative_to(root)):sha(p.read_bytes()) for p in root.rglob('*') if p.is_file()}
    bc = baseline_config()
    import wandb
    with wandb.init(entity=bc['wandb_entity'],project=bc['wandb_project'],job_type=naming.slug(stage),
                    name=naming.run_name(stage,'run',root.name),group=naming.group(stage,root.name),config=cfg,
                    settings=wandb.Settings(disable_git=True,disable_code=True)) as run:
        run.use_artifact(bc['data_artifact'])
        if stage!='step11' and run.use_artifact(bc['checkpoint_artifact']).digest!=bc['checkpoint_artifact_digest']:
            raise ValueError('Unexpected W&B checkpoint')
        run.summary.update(metrics(report))
        artifact = wandb.Artifact(naming.artifact(stage,root.name,'evidence'),type='runtime-evidence')
        for name in hashes:
            artifact.add_file(str(root/name),name=name)
        run.log_artifact(artifact).wait()
        with tempfile.TemporaryDirectory() as tmp:
            restored = Path(wandb.Api().artifact(artifact.qualified_name).download(root=tmp))
            actual = {str(p.relative_to(restored)):sha(p.read_bytes()) for p in restored.rglob('*') if p.is_file()}
            if actual!=hashes:
                raise ValueError('Artifact contents differ')
        result = dict(status='passed',wandb_url=run.url,artifact=artifact.qualified_name,
                      digest=artifact.digest,downloaded_files_verified=len(hashes))
    write_json(receipt,result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
