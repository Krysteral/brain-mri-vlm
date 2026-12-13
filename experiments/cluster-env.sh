# Shared setup for the validation comparisons and final evaluation.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch from the project root}"
cd "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
export MRI_WORK="${MRI_WORK:-/insomnia001/depts/edu/users/$USER}"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${MRI_CONDA_ENV:-$MRI_WORK/envs/smolmri}"
export HF_HOME="$MRI_WORK/cache/huggingface"
export TMPDIR="$MRI_WORK/tmp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
source_root="${MRI_SOURCE:-$(cat logs/source-root.txt)}"
checkpoint="${MRI_MERGED_MODEL:-$PWD/checkpoints/lora-finetune/13927137/merged-fp16}"
prepared="${MRI_PREPARED:-$PWD/data/prepared-v3-conservative-patients}"
run_dir="experiments/$experiment/runs/$SLURM_JOB_ID"
mkdir -p "experiments/$experiment/runs"
mkdir "$run_dir"
exec > >(tee "$run_dir/console.log") 2>&1
git rev-parse HEAD > "$run_dir/base-commit.txt"
files=(mri_vlm experiments/cluster-env.sh experiments/02-data-split/policy.json experiments/*/config.json "experiments/$experiment/run.sbatch")
git diff --quiet HEAD -- "${files[@]}" && test -z "$(git ls-files --others --exclude-standard -- "${files[@]}")" || {
    echo 'Commit code and settings before submission'; exit 1;
}
git archive HEAD "${files[@]}" > "$run_dir/source.tar"
python -m pip list --format=freeze > "$run_dir/requirements-installed.txt"
python -m pip check | tee "$run_dir/pip-check.txt"
python -m mri_vlm.environment | tee "$run_dir/cuda-check.txt"
python -m mri_vlm.data.verify --prepared "$prepared" --source "$source_root" --output "$run_dir/data-verification.json"
