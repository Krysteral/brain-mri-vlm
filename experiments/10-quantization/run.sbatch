#!/usr/bin/env bash
#SBATCH --job-name=mri-quantization
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:A6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/quantization-%j.out
set -euo pipefail
experiment=10-quantization
source "$SLURM_SUBMIT_DIR/experiments/cluster-env.sh"
python -u -m mri_vlm.experiments.comparison.run --stage quantization --source "$source_root" \
    --prepared "$prepared" --checkpoint "$checkpoint" --output "$run_dir"
python -m mri_vlm.experiments.comparison.verify --run-dir "$run_dir" --prepared "$prepared"
