#!/usr/bin/env bash
#SBATCH --job-name=mri-final-evaluation
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:A6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/final-evaluation-%j.out
set -euo pipefail
experiment=13-final-evaluation
source "$SLURM_SUBMIT_DIR/experiments/cluster-env.sh"
python -u -m mri_vlm.experiments.final_evaluation.run --source "$source_root" \
    --prepared "$prepared" --checkpoint "$checkpoint" --output "$run_dir" \
    --frozen "${MRI_FREEZE:?Set MRI_FREEZE to the frozen plan}" --resnet "${MRI_RESNET:?Set MRI_RESNET to the selected weights}"
python -m mri_vlm.experiments.final_evaluation.verify --run-dir "$run_dir" --prepared "$prepared"
