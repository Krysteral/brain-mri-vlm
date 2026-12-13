#!/usr/bin/env bash
#SBATCH --job-name=mri-verify-freeze
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --output=logs/verify-freeze-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test "$(git rev-parse HEAD)" = 1e2587d38af818408d06730bfffeb099aa13c5d6
git diff --quiet HEAD -- mri_vlm experiments
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$MRI_WORK/envs/smolmri"
export HF_HOME="$MRI_WORK/cache/huggingface"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export REF="experiments/11-resnet18/runs/local-mps-20261213"
export QUANT="experiments/10-quantization/runs/$QUANT_JOB"
export COMBINED="experiments/12-combined/runs/$COMBINED_JOB"
python -u - <<'PY'
from pathlib import Path
import hashlib
import os
import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, AutoModelForImageTextToText
from mri_vlm.common import PREPARED, read_csv
from mri_vlm.experiments.comparison.settings import read
from mri_vlm.experiments.comparison.verify import lines
from mri_vlm.experiments.resnet18.run import predict, model_for
from mri_vlm.experiments.resnet18.verify import verify_run

root = Path(os.environ['COMBINED'])
ref = Path('experiments/09-label-scoring/runs/14392295')
for folder,old in [('image1024','generate'),('combined','label_scoring')]:
    def signature(p):
        return [(r['path'],r['true_label'],r['prediction'],r['generated_token_ids']) for r in lines(p)]
    actual = signature(root/(folder+'-quality')/'predictions.jsonl')
    if len(actual)!=579 or actual!=signature(ref/(old+'-quality')/'predictions.jsonl'):
        raise ValueError('Archived validation mismatch for '+folder)
    print(folder,'reproduced all 579 Step 9 predictions and tokens')
for stage in ('QUANT','COMBINED'):
    run = Path(os.environ[stage])
    if (run/'base-commit.txt').read_text().strip()!='1e2587d38af818408d06730bfffeb099aa13c5d6':
        raise ValueError('Unexpected run source')
    if read(run/'run.json')['slurm_job_id']!=run.name:
        raise ValueError('Job ID mismatch')
weights = Path(os.environ['MRI_RESNET'])
folder = Path(os.environ['REF'])
run = verify_run(folder,PREPARED,weights)
net = model_for('cpu')
net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
val = sorted(read_csv(PREPARED/'validation.csv'),key=lambda r:r['path'])
pred = predict(net,val,Path(Path('logs/source-root.txt').read_text().strip()),run['config'],'cpu')
if pred!=lines(folder/'predictions.jsonl'):
    raise ValueError('ResNet validation replay mismatch')
print('Verified ResNet checkpoint and reproduced all 579 predictions on cluster CPU')
zero = read(Path('experiments/04-zero-shot/config.json'))
model = Path(snapshot_download(zero['model_id'],revision=zero['revision'],local_files_only=True))
with (model/'model.safetensors').open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!='d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2':
        raise ValueError('Zero-shot checkpoint mismatch')
AutoProcessor.from_pretrained(model,local_files_only=True)
AutoModelForImageTextToText.from_pretrained(model,local_files_only=True,dtype=torch.float16,use_safetensors=True,attn_implementation=zero['attention'])
print('Loaded verified offline zero-shot checkpoint and processor')
PY
python -m mri_vlm.experiments.final_evaluation.freeze --quant "$QUANT" --combined "$COMBINED" \
    --resnet-run "$REF" --resnet "$MRI_RESNET" --output "$MRI_FREEZE"
