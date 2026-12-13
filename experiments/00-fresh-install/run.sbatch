#!/usr/bin/env bash
#SBATCH --job-name=mri-fresh-install
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:A6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/fresh-install-%j.out
# Clean-room check of requirements/cluster.txt: build a new Conda environment
# from the pins with no pip cache, verify it, then rerun the archived 8-image
# FP16 precision check and compare its predictions with job 13924504.
# Needs the model and Kaggle images already cached (README "Data and model").
# Submit from the checkout: sbatch experiments/00-fresh-install/run.sbatch
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch on Insomnia}"
cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"
test -f requirements/cluster.txt || { echo 'requirements/cluster.txt is missing'; exit 2; }
export MRI_WORK="${MRI_WORK:-/insomnia001/depts/edu/users/$USER}"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS="$MRI_WORK/cache/conda"
export PIP_NO_CACHE_DIR=1
export HF_HOME="$MRI_WORK/cache/huggingface"
export KAGGLEHUB_CACHE="$MRI_WORK/cache/kaggle"
export TMPDIR="$MRI_WORK/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$MRI_WORK/envs"
run_dir="experiments/00-fresh-install/runs/$SLURM_JOB_ID"
mkdir -p experiments/00-fresh-install/runs
mkdir "$run_dir"
exec > >(tee "$run_dir/console.log") 2>&1
env_dir="${MRI_FRESH_ENV:-$MRI_WORK/envs/smolmri-fresh-$SLURM_JOB_ID}"
printf 'Job: %s\nHost: %s\nEnvironment: %s\n' "$SLURM_JOB_ID" "$(hostname)" "$env_dir"
date -u '+Started UTC: %Y-%m-%dT%H:%M:%SZ'
git rev-parse HEAD > "$run_dir/base-commit.txt"
cp requirements/cluster.txt "$run_dir/requirements-pinned.txt"

step() { printf '%s\t%s\n' "$1" "$2" >> "$run_dir/exit-status.tsv"; }

conda create --yes --override-channels --channel conda-forge --prefix "$env_dir" python=3.11.18 pip
conda activate "$env_dir"
python --version | tee "$run_dir/python-version.txt"
if python -m pip install -r requirements/cluster.txt > "$run_dir/pip-install.log" 2>&1; then
    step pip-install 0
else
    step pip-install $?
    tail -40 "$run_dir/pip-install.log"
    exit 1
fi
python -m pip freeze > "$run_dir/pip-freeze.txt"
if python -m pip check | tee "$run_dir/pip-check.txt"; then step pip-check 0; else step pip-check 1; fi

# Every pinned package must be installed at exactly its pinned version.
rc=0
python - "$run_dir" <<'PY' || rc=$?
import json, re, sys
from importlib import metadata
from pathlib import Path
run = Path(sys.argv[1])
norm = lambda name: re.sub(r'[-_.]+', '-', name).lower()
pins = {}
for line in (run / 'requirements-pinned.txt').read_text().splitlines():
    line = line.split('#')[0].strip()
    if line and not line.startswith('-') and '==' in line:
        name, version = line.split('==', 1)
        pins[norm(name)] = version.strip()
installed = {norm(d.metadata['Name']): d.version for d in metadata.distributions()}
diff = {name: {'pinned': version, 'installed': installed.get(name)}
        for name, version in pins.items() if installed.get(name) != version}
(run / 'pin-check.json').write_text(json.dumps({'pinned': len(pins), 'mismatched': diff}, indent=2) + '\n')
print(f'{len(pins)} pins, {len(diff)} mismatched')
sys.exit(1 if diff else 0)
PY
step pin-check "$rc"

if python -m mri_vlm.environment | tee "$run_dir/cuda-check.txt"; then step cuda-check 0; else step cuda-check 1; fi

rc=0
python - <<'PY' | tee "$run_dir/import-check.txt" || rc=$?
import importlib, pkgutil, sys
import mri_vlm
failed = []
names = [m.name for m in pkgutil.walk_packages(mri_vlm.__path__, 'mri_vlm.') if m.name != 'mri_vlm.environment']
for name in names:
    try:
        importlib.import_module(name)
    except Exception as error:
        failed.append(f'{name}: {type(error).__name__}: {error}')
print(f'{len(names) - len(failed)} of {len(names)} modules imported')
print('\n'.join(failed))
sys.exit(1 if failed else 0)
PY
step import-check "$rc"

# Same 8 validation images, FP16, as the archived precision check.
source_root="${MRI_SOURCE:-$(cat logs/source-root.txt)}"
reference=experiments/03-precision-check/runs/13924504/fp16/predictions.jsonl
if python -u -m mri_vlm.inference.evaluate --source "$source_root" --precision fp16 \
    --output "$run_dir/fp16"; then
    step fp16-evaluate 0
    rc=0
    python - "$reference" "$run_dir/fp16/predictions.jsonl" "$run_dir/prediction-match.json" <<'PY' || rc=$?
import json, sys
load = lambda p: {r['path']: r for r in map(json.loads, open(p))}
ref, new = load(sys.argv[1]), load(sys.argv[2])
fields = ['prediction', 'generated_token_ids', 'input_tokens', 'pixel_values_shape']
diff = {path: {f: [ref[path].get(f), new.get(path, {}).get(f)] for f in fields
               if ref[path].get(f) != new.get(path, {}).get(f)}
        for path in ref}
diff = {path: d for path, d in diff.items() if d}
json.dump({'reference': sys.argv[1], 'images': len(ref), 'differences': diff},
          open(sys.argv[3], 'w'), indent=2)
print(f'{len(ref) - len(diff)} of {len(ref)} predictions match the archived run exactly')
sys.exit(1 if diff or set(new) != set(ref) else 0)
PY
    step prediction-match "$rc"
else
    step fp16-evaluate $?
fi

date -u '+Finished UTC: %Y-%m-%dT%H:%M:%SZ'
cat "$run_dir/exit-status.tsv"
! grep -qv $'\t0$' "$run_dir/exit-status.tsv"
