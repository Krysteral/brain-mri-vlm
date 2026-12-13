"""Check the saved selection, weights, validation coverage and scores independently."""
import argparse
import json
from pathlib import Path

from mri_vlm.common import PREPARED, read_csv, sha, assert_matches
from mri_vlm.data.verify import validate_manifests
from mri_vlm.experiments.resnet18.run import CONFIG
from mri_vlm.inference.evaluate import LABELS
from mri_vlm.inference.prediction_check import verify_predictions


def verify_run(root, prepared, weights):
    validate_manifests(prepared)
    run = json.loads((root/'run.json').read_text())
    if run['status'] != 'passed' or run['test_set_inference'] or run['labels'] != LABELS:
        raise ValueError('Invalid ResNet validation run')
    if run['config'] != json.loads(CONFIG.read_text()) or run['train_images'] != 3279 or run['validation_images'] != 579:
        raise ValueError('Wrong training settings or counts')
    if run['source_sha256'] != sha((Path(__file__).parent/'run.py').read_bytes()):
        raise ValueError('Training code changed')
    for split in ('train','validation'):
        if run['manifests'][split] != sha((prepared/f'{split}.csv').read_bytes()):
            raise ValueError('Training or validation manifest changed')
    if sha(weights.read_bytes()) != run['weights_sha256']:
        raise ValueError('ResNet checkpoint changed')
    if [e['epoch'] for e in run['epochs']] != list(range(1,run['config']['epochs']+1)):
        raise ValueError('Missing epochs')
    best = max(run['epochs'], key=lambda e:e['macro_f1'])
    if run['selected_epoch'] != best['epoch']:
        raise ValueError('Wrong epoch selected')
    predictions = root/'predictions.jsonl'
    if sha(predictions.read_bytes()) != run['predictions_sha256']:
        raise ValueError('Prediction file changed')
    metrics = verify_predictions(read_csv(prepared/'validation.csv'),
                                 [json.loads(line) for line in predictions.read_text().splitlines()],
                                 json.loads((root/'selected-images.json').read_text()),run['metrics'])
    for key in ('macro_f1','accuracy'):
        assert_matches(metrics[key],best[key])
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    parser.add_argument('--weights',type=Path,required=True)
    args = parser.parse_args()
    run = verify_run(args.run_dir,args.prepared,args.weights)
    print('Verified epoch',run['selected_epoch'],run['metrics'])
