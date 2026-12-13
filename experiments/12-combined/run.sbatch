#!/usr/bin/env bash
#SBATCH --job-name=mri-combined
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:A6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/combined-%j.out
set -euo pipefail
experiment=12-combined
source "$SLURM_SUBMIT_DIR/experiments/cluster-env.sh"
python -u -m mri_vlm.experiments.comparison.run --stage combined --source "$source_root" \
    --prepared "$prepared" --checkpoint "$checkpoint" --output "$run_dir"
python -m mri_vlm.experiments.comparison.verify --run-dir "$run_dir" --prepared "$prepared"
