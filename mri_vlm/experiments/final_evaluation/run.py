"""Run the frozen held-out comparison once, after both paired validation experiments pass."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil

from mri_vlm.common import PREPARED, REPO, read_csv, sha
from mri_vlm.experiments.baseline_benchmark.run import verify_checkpoint
from mri_vlm.experiments.comparison.settings import read
from mri_vlm.experiments.final_evaluation.freeze import check_plan
from mri_vlm.experiments.final_evaluation.verify import report, verify_predictions
from mri_vlm.experiments.resnet18.run import model_for, predict
from mri_vlm.inference.benchmark import configure_processor, check_decode, infer_batch
from mri_vlm.inference.evaluate import generate_predictions, runtime_snapshot, write_json
from mri_vlm.inference.merged import load_merged


def evaluate(name, plan, args, rows):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = plan['models'][name]
    folder = args.output/name
    folder.mkdir()
    torch.manual_seed(cfg['seed'])
    if name == 'zero_shot':
        kwargs = dict(revision=cfg['revision'],local_files_only=True)
        processor = AutoProcessor.from_pretrained(cfg['model_id'],**kwargs)
        model = AutoModelForImageTextToText.from_pretrained(
            cfg['model_id'],dtype=torch.float16,attn_implementation=cfg['attention'],use_safetensors=True,**kwargs).to('cuda')
        preds = generate_predictions(model,processor,cfg,rows,args.source,folder)
    elif name == 'resnet18':
        net = model_for('cuda')
        net.load_state_dict(torch.load(args.resnet,map_location='cpu',weights_only=True))
        preds = predict(net,rows,args.source,cfg,'cuda')
        (folder/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in preds))
    else:
        processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
        processor.tokenizer.padding_side = cfg['padding_side']
        configure_processor(processor,cfg)
        check_decode(processor,cfg)
        model,info = load_merged(args.checkpoint,cfg)
        write_json(folder/'model-runtime.json',info)
        messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':cfg['prompt']}]}]
        prompt = processor.apply_chat_template(messages,add_generation_prompt=True)
        (folder/'rendered-prompt.txt').write_text(prompt)
        preds = []
        b = plan['batch_size']
        with (folder/'predictions.jsonl').open('x') as stream:
            for i in range(0,len(rows),b):
                batch = infer_batch(model,processor,cfg,rows[i:i+b],args.source,prompt)
                preds.extend(batch)
                for p in batch:
                    stream.write(json.dumps(p)+'\n')
                stream.flush()
    write_json(folder/'metrics.json',verify_predictions(rows,preds))


def main():
    import torch
    from huggingface_hub import snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source','checkpoint','resnet','frozen','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--prepared',type=Path,default=PREPARED)
    args = parser.parse_args()
    args.source = args.source.resolve()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Use an Insomnia GPU allocation')
    plan = check_plan(args.frozen,args.prepared,args.resnet)
    bc = plan['models']['baseline']
    if torch.cuda.get_device_name(0) != bc['gpu'] or os.environ['SLURM_CPUS_PER_TASK']!='4':
        raise ValueError('Expected one RTX A6000 and four CPU threads')
    torch.set_num_threads(4)
    if read(args.output/'data-verification.json')['source_inventory_sha256'] != read(
            REPO/'experiments/02-data-split/policy.json')['source_inventory_sha256']:
        raise ValueError('Unexpected input inventory')
    write_json(args.output/'checkpoint-verification.json',verify_checkpoint(args.checkpoint,REPO/bc['reference_run']))
    zero = plan['models']['zero_shot']
    snapshot_download(zero['model_id'],revision=zero['revision'],local_files_only=True)
    write_json(args.output/'environment.json',runtime_snapshot(torch))
    shutil.copyfile(args.frozen,args.output/'frozen.json')
    rows = sorted(read_csv(args.prepared/'test.csv'),key=lambda r:r['path'])
    # A second submission using this frozen plan must not silently consume the holdout again.
    with args.frozen.with_suffix('.started').open('x') as lock:
        lock.write(f"{os.environ['SLURM_JOB_ID']} {sha(args.frozen.read_bytes())}\n")
    for name in plan['models']:
        print('Evaluating', name, flush=True)
        evaluate(name,plan,args,rows)
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.output/'summary.json',report(args.output,args.prepared))
    print('Verified all test predictions and the test-relative gate')


if __name__ == '__main__':
    main()
