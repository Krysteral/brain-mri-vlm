"""Fine-tune ImageNet ResNet-18. Only the training and validation splits are used here."""
import argparse
from datetime import datetime, timezone
import json
import math
import platform
from pathlib import Path
import time

from mri_vlm.common import PREPARED, REPO, read_csv, sha
from mri_vlm.data.verify import validate_manifests
from mri_vlm.inference.evaluate import LABELS, score_predictions, write_json
from mri_vlm.inference.prediction_check import verify_predictions

CONFIG = REPO / 'experiments/11-resnet18/config.json'


class Scans:
    def __init__(self, rows, source, size):
        from torchvision import transforms as T
        self.rows = rows
        self.source = source.resolve()
        self.transform = T.Compose([
            T.Resize((size, size)), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image, ImageOps
        row = self.rows[index]
        path = (self.source / row['path']).resolve()
        if not path.is_relative_to(self.source):
            raise ValueError('Image path escapes source root')
        with Image.open(path) as im:
            x = self.transform(ImageOps.exif_transpose(im).convert('RGB'))
        return x, LABELS.index(row['label'])


def model_for(device, weights=None):
    import torch
    from torchvision.models import resnet18
    net = resnet18(weights=weights, progress=False)
    net.fc = torch.nn.Linear(net.fc.in_features, len(LABELS))
    return net.to(device)


def predict(net, rows, source, cfg, device):
    import torch
    loader = torch.utils.data.DataLoader(Scans(rows, source, cfg['image_size']), batch_size=cfg['batch_size'])
    net.eval()
    labels = []
    with torch.inference_mode():
        for x, _ in loader:
            logits = net(x.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite ResNet logits')
            labels.extend(logits.argmax(1).tolist())
    return [dict(path=r['path'], true_label=r['label'], prediction=LABELS[y], raw_response=LABELS[y])
            for r, y in zip(rows, labels, strict=True)]


def train(args):
    import torch
    import torchvision
    from torchvision.models import ResNet18_Weights

    cfg = json.loads(CONFIG.read_text())
    validate_manifests(args.prepared)
    train_rows = read_csv(args.prepared/'train.csv')
    val = sorted(read_csv(args.prepared/'validation.csv'), key=lambda r: r['path'])
    selected = [{k:r[k] for k in ('path','label','sha256','group_id')} for r in val]
    for row in train_rows + val:
        p = (args.source/row['path']).resolve()
        if not p.is_relative_to(args.source.resolve()) or sha(p.read_bytes()) != row['sha256']:
            raise ValueError(f"Image checksum mismatch: {row['path']}")
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    device = args.device
    weights = ResNet18_Weights[cfg['weights']]
    net = model_for(device, weights)
    pretrained = Path(torch.hub.get_dir())/'checkpoints'/Path(weights.url).name
    if sha(pretrained.read_bytes()) != cfg['weights_sha256']:
        raise ValueError('ImageNet weight checksum mismatch')
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    loader = torch.utils.data.DataLoader(Scans(train_rows, args.source, cfg['image_size']),
                                         batch_size=cfg['batch_size'], shuffle=True,
                                         generator=torch.Generator().manual_seed(cfg['seed']))
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    if args.weights.exists():
        raise FileExistsError(args.weights)
    record = dict(status='running', config=cfg, labels=LABELS, device=device, torch=torch.__version__,
                  torchvision=torchvision.__version__, platform=platform.platform(), python=platform.python_version(),
                  started_utc=datetime.now(timezone.utc).isoformat(), test_set_inference=False,
                  source_sha256=sha(Path(__file__).read_bytes()), train_images=len(train_rows),
                  validation_images=len(val), epochs=[], criterion='validation macro-F1',
                  manifests={s:sha((args.prepared/f'{s}.csv').read_bytes()) for s in ('train','validation')})
    write_json(root/'run.json', record)
    write_json(root/'selected-images.json', selected)
    best = -1
    for epoch in range(1, cfg['epochs']+1):
        start = time.monotonic()
        net.train()
        loss_sum = 0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()*len(y)
        if not math.isfinite(loss_sum):
            raise ValueError('Nonfinite training loss')
        preds = predict(net, val, args.source, cfg, device)
        metrics = score_predictions(preds)
        verify_predictions(val, preds, selected, metrics)
        entry = dict(epoch=epoch, loss=loss_sum/len(train_rows), accuracy=metrics['accuracy'],
                     macro_f1=metrics['macro_f1'], seconds=time.monotonic()-start)
        record['epochs'].append(entry)
        print(entry, flush=True)
        if metrics['macro_f1'] > best:
            best = metrics['macro_f1']
            record.update(selected_epoch=epoch, metrics=metrics)
            torch.save({k:v.cpu() for k,v in net.state_dict().items()}, args.weights)
            (root/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in preds))
        write_json(root/'run.json', record)
    net.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    saved = [json.loads(line) for line in (root/'predictions.jsonl').read_text().splitlines()]
    if predict(net, val, args.source, cfg, device) != saved:
        raise ValueError('Reloaded checkpoint differs on validation')
    record.update(status='passed', weights_sha256=sha(args.weights.read_bytes()),
                  predictions_sha256=sha((root/'predictions.jsonl').read_bytes()),
                  finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(root/'run.json', record)
    print('Verified all validation predictions after reload. Best epoch:', record['selected_epoch'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda','mps','cpu'], default='cuda')
    train(parser.parse_args())
