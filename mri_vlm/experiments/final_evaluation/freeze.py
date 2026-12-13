"""Select from verified validation runs before any test inference."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from mri_vlm import naming
from mri_vlm.common import PREPARED, REPO, assert_matches, canonical, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.comparison.settings import read, baseline_config, inference_config
from mri_vlm.experiments.comparison.verify import verify_run
from mri_vlm.experiments.resnet18.verify import verify_run as verify_resnet


def select(quant, combined):
    cfg = read(REPO/naming.config_path('step13'))
    if (cfg['quality_max_macro_f1_drop'] != 0.02 or cfg['quality_max_invalid_count'] != 0
            or cfg['references'] != ['zero_shot','resnet18','baseline']
            or cfg['candidates'] != ['int8','nf4','image1024','combined'] or cfg['test_images'] != 1600):
        raise ValueError('Final protocol changed')
    decisions = {}
    for stage,report,names in [('step10',quant,['int8','nf4']),('step12',combined,['image1024','combined'])]:
        if report['stage'] != stage or report['status'] != 'passed' or report['test_set_inference']:
            raise ValueError('Expected both completed validation experiments')
        decisions.update({v:report['comparisons'][v]['quality_gate_passed'] for v in names})
    return cfg, decisions


def make_plan(quant, combined, resnet_run, resnet, prepared):
    validate_manifests(prepared)
    reports = []
    for root in (quant,combined):
        if read(root/'run.json')['status'] != 'passed':
            raise ValueError('Validation is not complete')
        report = verify_run(root,prepared)
        assert_matches(read(root/'summary.json'),report)
        reports.append(report)
    cfg, decisions = select(*reports)
    saved = verify_resnet(resnet_run,prepared,resnet)
    bc = baseline_config()
    models = {'zero_shot':read(REPO/naming.config_path('step4')), 'resnet18':saved['config'],
              'baseline':inference_config(bc,'baseline')}
    for name,passed in decisions.items():
        if passed:
            models[name] = inference_config(bc,name)
    evidence = {}
    for name,path in [('quantization',quant/'summary.json'),('combined',combined/'summary.json'),
                      ('resnet18',resnet_run/'run.json')]:
        evidence[name] = dict(path=str(path.resolve().relative_to(REPO)),sha256=sha(path.read_bytes()))
    return dict(protocol=cfg, models=models, validation_passed=decisions, evidence=evidence,
                resnet_sha256=saved['weights_sha256'],batch_size=4,
                validation_sha256=sha((prepared/'validation.csv').read_bytes()),
                test_sha256=sha((prepared/'test.csv').read_bytes()))


def check_plan(path, prepared, resnet):
    record = read(path)
    plan = record['plan']
    if record['digest'] != sha(canonical(plan)):
        raise ValueError('Frozen plan changed')
    roots = []
    for name in ('quantization','combined','resnet18'):
        p = (REPO/plan['evidence'][name]['path']).resolve()
        if not p.is_relative_to(REPO):
            raise ValueError('Evidence must be under the project root')
        roots.append(p.parent)
    if make_plan(*roots,resnet,prepared) != plan:
        raise ValueError('Validation evidence, configuration or weights changed since freeze')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('quant','combined','resnet-run','resnet','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args = parser.parse_args()
    plan = make_plan(args.quant,args.combined,args.resnet_run,args.resnet,args.prepared)
    record = dict(plan=plan, digest=sha(canonical(plan)),frozen_utc=datetime.now(timezone.utc).isoformat())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        f.write(canonical(record))
    print('Frozen:',list(plan['models']),record['digest'])


if __name__ == '__main__':
    main()
