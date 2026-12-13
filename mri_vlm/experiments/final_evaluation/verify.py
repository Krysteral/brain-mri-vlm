"""Check test coverage, predictions and the final test-relative quality gate."""
import argparse
from collections import Counter
from pathlib import Path

from mri_vlm.common import PREPARED, assert_matches, canonical, read_csv, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.comparison.settings import read
from mri_vlm.experiments.comparison.verify import lines
from mri_vlm.inference.evaluate import LABELS, parse_prediction, score_predictions
from mri_vlm.inference.prediction_check import recompute_metrics


def verify_predictions(rows, predictions):
    if (len(rows)!=1600 or any(r['split']!='test' for r in rows)
            or len({r['path'] for r in rows})!=1600 or Counter(r['label'] for r in rows)!=dict.fromkeys(LABELS,400)):
        raise ValueError('Expected all 1,600 unique frozen test images')
    for row,p in zip(rows,predictions,strict=True):
        if (p['path']!=row['path'] or p['true_label']!=row['label']
                or parse_prediction(p['raw_response'])!=p['prediction']):
            raise ValueError('Test coverage or parsed label mismatch')
    scores = score_predictions(predictions)
    assert_matches(scores,recompute_metrics(predictions))
    return scores


def report(root, prepared):
    validate_manifests(prepared)
    frozen = read(root/'frozen.json')
    plan = frozen['plan']
    if sha(canonical(plan))!=frozen['digest'] or sha((prepared/'test.csv').read_bytes())!=plan['test_sha256']:
        raise ValueError('Plan or held-out manifest changed')
    rows = sorted(read_csv(prepared/'test.csv'),key=lambda r:r['path'])
    quality = {}
    for name in plan['models']:
        folder = root/name
        predictions = lines(folder/'predictions.jsonl')
        if name=='combined' and any(p['generated_token_ids']!=[plan['models'][name]['label_token_ids'][p['prediction']]]
                                    for p in predictions):
            raise ValueError('Label-scoring token mismatch')
        quality[name] = verify_predictions(rows,predictions)
        assert_matches(read(folder/'metrics.json'),quality[name])
    baseline = quality['baseline']['macro_f1']
    floor = baseline - plan['protocol']['quality_max_macro_f1_drop']
    comparisons = {name:dict(macro_f1_change=q['macro_f1']-baseline,
                              quality_gate_passed=q['macro_f1']>=floor and q['invalid_count']==0)
                   for name,q in quality.items() if name in plan['protocol']['candidates']}
    return dict(status='passed',test_set_inference=True,plan_sha256=frozen['digest'],
                test_macro_f1_floor=floor,quality=quality,comparisons=comparisons)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args = parser.parse_args()
    result = report(args.run_dir,args.prepared)
    assert_matches(read(args.run_dir/'summary.json'),result)
    print('Verified all held-out predictions:',result['comparisons'])
