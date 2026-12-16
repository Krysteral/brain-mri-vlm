#!/usr/bin/env bash
#SBATCH --job-name=mri-resnet18
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:A6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/resnet18-%j.out
set -euo pipefail
experiment=14-resnet18-benchmark
source "$SLURM_SUBMIT_DIR/experiments/cluster-env.sh"
python -u -m mri_vlm.experiments.resnet18.benchmark \
    --source "$source_root" --prepared "$prepared" --output "$run_dir" \
    --weights "${MRI_RESNET:-$PWD/checkpoints/resnet18/local-mps-20261213.pt}"
