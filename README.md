# brain-mri-vlm

Profile-driven inference optimization of SmolVLM-500M-Instruct for four-class brain MRI classification (glioma, meningioma, no tumor, pituitary). COMS 6998 HPML, Fall 2026, Team 32.

This README covers setup and reproduction only. Results live in each run's evidence folder and in the team's [W&B project](https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm).

## Repository layout

| Path | Contents |
| --- | --- |
| `mri_vlm/` | All code, run as modules from the repo root: `data/` (split preparation and verification), `inference/` (evaluation, benchmark, stage profiling), `training/` (LoRA), `experiments/<name>/` (run, publish and verify each experiment) |
| `experiments/NN-name/` | Each experiment's `config.json`, Slurm launchers (`run.sbatch`, `publish.sbatch`), `summary.json`, and archived evidence under `runs/<slurm-job-id>/` |
| `requirements/` | `cluster.txt` (full pinned Insomnia environment), `data.txt` (data-preparation pins), `cluster.in` (unpinned inventory) |

Archived run folders are evidence. Don't edit them; a new run writes a new `runs/<job-id>/` folder.

## Fixed comparison protocol

- Model: `HuggingFaceTB/SmolVLM-500M-Instruct` at revision `753c1752602b5e739af7a7fa6947a635051897a3`, LoRA fine-tuned and merged to FP16.
- Hardware: one NVIDIA RTX A6000 on Insomnia, 4 CPU threads. Before/after comparisons run in the same allocation.
- Batch size 4. Each of the three timing trials uses 10 warm-up batches followed by 50 measured batches.
- Quality gate: validation macro-F1 within 0.02 of the FP16 baseline, with zero invalid outputs. The 1,600-image test set is used once, after settings are frozen on validation.

## Environment on Insomnia

Run setup inside a compute allocation, using your own UNI and work root:

```bash
srun --account=edu --partition=short --gres=gpu:A6000:1 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G \
  --time=02:00:00 --pty bash -l
```

```bash
export MRI_WORK="/insomnia001/depts/edu/users/$USER"
export MRI_CONDA_ENV="$MRI_WORK/envs/smolmri"
export CONDA_PKGS_DIRS="$MRI_WORK/cache/conda"
export PIP_CACHE_DIR="$MRI_WORK/cache/pip"
export HF_HOME="$MRI_WORK/cache/huggingface"
export KAGGLEHUB_CACHE="$MRI_WORK/cache/kaggle"
export TMPDIR="$MRI_WORK/tmp"
export WANDB_CACHE_DIR="$MRI_WORK/cache/wandb/artifacts"
export WANDB_DATA_DIR="$MRI_WORK/cache/wandb/staging"
export WANDB_BASE_URL="https://api.forge.coreweave.com"
mkdir -p "$MRI_WORK/envs" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" \
  "$HF_HOME" "$KAGGLEHUB_CACHE" "$TMPDIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
```

Create the environment once:

```bash
git clone https://github.com/oowenn/brain-mri-vlm.git "$MRI_WORK/brain-mri-vlm"
cd "$MRI_WORK/brain-mri-vlm"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create --yes --override-channels --channel conda-forge \
  --prefix "$MRI_CONDA_ENV" python=3.11.18 pip
conda activate "$MRI_CONDA_ENV"
python -m pip install -r requirements/cluster.txt
python -m pip check
mkdir -p logs wandb
```

`requirements/cluster.txt` pins the environment the recorded runs used: Python 3.11.18, PyTorch 2.9.1+cu126, Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.48.2 and W&B 0.31.0. A clean install from these pins has not yet been verified. If a pin fails to install, record the difference rather than silently upgrading.

When you come back after a disconnect, don't reinstall. Repeat the `export` block, then activate the environment and `cd` into the checkout.

## Data and model

Use the frozen split manifests rather than regenerating splits. Log in to W&B with your own account on the team `coms6998-team32-fall2026`:

```bash
wandb login --host https://api.forge.coreweave.com
wandb artifact get \
  coms6998-team32-fall2026/brain-mri-vlm/brain-mri-manifests:v2 \
  --root data/prepared-v3-conservative-patients
```

Download the Kaggle source images (version 2) and prefetch the pinned model. The evaluator loads the model with `local_files_only=True`.

```bash
python - <<'PY'
from pathlib import Path
import kagglehub
from huggingface_hub import snapshot_download

source = Path(kagglehub.dataset_download(
    "masoudnickparvar/brain-tumor-mri-dataset/versions/2"
)).resolve()
assert (source / "Training").is_dir() and (source / "Testing").is_dir()
Path("logs/source-root.txt").write_text(str(source) + "\n")
snapshot_download(
    "HuggingFaceTB/SmolVLM-500M-Instruct",
    revision="753c1752602b5e739af7a7fa6947a635051897a3",
    allow_patterns=["*.json", "*.txt", "*.safetensors"],
)
PY
```

Restore the merged LoRA checkpoint for the benchmark, profiling and image-size launchers:

```bash
wandb artifact get \
  coms6998-team32-fall2026/brain-mri-vlm/lora-finetune-13927137-checkpoints:v0 \
  --root checkpoints/lora-finetune/13927137
```

The launchers load `checkpoints/lora-finetune/13927137/merged-fp16` by default; set `MRI_MERGED_MODEL` to use another folder. A checkpoint restored before 18 Nov 2026 sits under `checkpoints/step5/13927137`; move it with `mv checkpoints/step5 checkpoints/lora-finetune`. The artifact's old name, `step5-13927137-checkpoints`, no longer resolves.

The dataset is Masoud Nickparvar's [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), Kaggle version 2, CC BY 4.0. Keep source images, weights, credentials and W&B caches out of Git.

## Run an experiment

Submit from the checkout on the login node. Each launcher activates the environment, snapshots the tracked source into its run folder, and records package checks and the GPU identity.

```bash
cd "$MRI_WORK/brain-mri-vlm"
export MRI_WORK="/insomnia001/depts/edu/users/$USER"
export MRI_CONDA_ENV="$MRI_WORK/envs/smolmri"
export WANDB_BASE_URL="https://api.forge.coreweave.com"
mkdir -p logs
sbatch experiments/03-precision-check/run.sbatch
```

After the GPU job finishes, upload and verify its evidence with the matching publisher:

```bash
MRI_RUN_DIR=experiments/03-precision-check/runs/<job-id> \
  sbatch experiments/03-precision-check/publish.sbatch
```

| Experiment | Launcher | Entry point |
| --- | --- | --- |
| Data split | `experiments/02-data-split/prepare.sbatch`, `finalize.sbatch` | `mri_vlm.data.prepare`, `mri_vlm.data.finalize` |
| Precision check (FP16 / INT8 / INT4, 8 images) | `experiments/03-precision-check/run.sbatch` | `mri_vlm.inference.evaluate` |
| Zero-shot validation | `experiments/04-zero-shot/run.sbatch` | `mri_vlm.inference.evaluate` |
| LoRA fine-tune and merge | `experiments/05-lora-finetune/run.sbatch` | `mri_vlm.training.train_lora` |
| Batch sweep and FP16 baseline | `experiments/06-baseline-benchmark/run.sbatch` | `mri_vlm.experiments.baseline_benchmark.run` |
| Stage profiling | `experiments/07-stage-profile/run.sbatch` | `mri_vlm.experiments.stage_profile.run` |
| Image-size comparison | `experiments/08-image-size/run.sbatch` | `mri_vlm.experiments.image_size.run` |
| Decode: generate vs label scoring (1,024 px) | `experiments/09-label-scoring/run.sbatch` | `mri_vlm.experiments.label_scoring.run` |
| FP16 vs INT8 vs NF4 at 2,048 px | `experiments/10-quantization/run.sbatch` | `mri_vlm.experiments.comparison.run` |
| ResNet-18 quality reference | Python command below | `mri_vlm.experiments.resnet18.run` |
| Matched image-size and decode comparison | `experiments/12-combined/run.sbatch` | `mri_vlm.experiments.comparison.run` |
| Frozen test evaluation | `experiments/13-final-evaluation/run.sbatch` | `mri_vlm.experiments.final_evaluation.run` |
| Clean-room install from the pins | `experiments/00-fresh-install/run.sbatch` | (shell checks, then `mri_vlm.inference.evaluate`) |

Commit changes before submitting. The Slurm launchers archive the source used for each run. Quantization, the combined benchmark and the final evaluation save it as `source.tar` alongside the Git revision.

GPU entry points require a Slurm allocation and the RTX A6000 named in `experiments/03-precision-check/config.json`. Another GPU needs its own recorded configuration, and its timings are not comparable with the A6000 runs. Don't set `SLURM_JOB_ID` by hand to bypass the check.

### Validation and final evaluation

The team completed the held-out evaluation in [job 14397907](experiments/13-final-evaluation/runs/14397907/). For reporting, use the [saved test metrics](experiments/13-final-evaluation/summary.json) and [matched validation timings](experiments/12-combined/summary.json). You can check the saved predictions against the frozen manifests without running inference again.

```bash
python -m mri_vlm.experiments.final_evaluation.verify --run-dir experiments/13-final-evaluation/runs/14397907
```

#### Reproducing the study

Run each three-way comparison in a single A6000 allocation. The order rotates across seeds 42, 43 and 44. Each variant gets 150 measured batches, a separate five-stage profile and all 579 validation images. The combined benchmark measures the full change from 2,048 px generation to 1,024 px label scoring directly. Use only the uninstrumented timings for speedups.

```bash
sbatch experiments/10-quantization/run.sbatch
sbatch experiments/12-combined/run.sbatch
```

For a new ResNet-18 reference, use a fresh run ID and download the ImageNet weights on first use. The archived run used Apple MPS. Use `--device cuda` on an allocated GPU. This model supplies a quality comparison only. Keep the selected weights outside Git and use the same file for verification and test.

```bash
id="resnet-$(date +%Y%m%d-%H%M%S)"
ref="experiments/11-resnet18/runs/$id"
export MRI_RESNET="$PWD/checkpoints/resnet18/$id.pt"
python -m mri_vlm.experiments.resnet18.run --device mps \
  --source "$(cat logs/source-root.txt)" --output "$ref" --weights "$MRI_RESNET"
python -m mri_vlm.experiments.resnet18.verify --run-dir "$ref" --weights "$MRI_RESNET"
```

After both comparisons pass verification, set `QUANT_JOB` and `COMBINED_JOB` to their Slurm IDs. Set `ref` and `MRI_RESNET` to the chosen run and its weights on Insomnia. Use the activated environment and the pinned zero-shot model cache.

```bash
export MRI_FREEZE="$PWD/experiments/13-final-evaluation/frozen.json"
python -m mri_vlm.experiments.final_evaluation.freeze \
  --quant "experiments/10-quantization/runs/${QUANT_JOB:?}" \
  --combined "experiments/12-combined/runs/${COMBINED_JOB:?}" \
  --resnet-run "${ref:?}" --resnet "${MRI_RESNET:?}" --output "$MRI_FREEZE" &&
  sbatch experiments/13-final-evaluation/run.sbatch
```

The plan includes zero-shot, ResNet-18, merged FP16 and every variant that passed the validation quality gate. The job verifies the plan, writes a `.started` file before inference and evaluates each model once on all 1,600 test images. Review any interruption before retrying. The final quality floor uses the measured test FP16 macro-F1 minus 0.02, with zero invalid outputs.

Each job verifies its own results. To publish a verified run separately, use `python -m mri_vlm.experiments.comparison.publish --run-dir "$run_dir"` with the quantization, ResNet-18, combined benchmark or final evaluation directory. For ResNet-18, include `--resnet "$MRI_RESNET"`. The publisher checks the downloaded evidence against the local files.

## Local development

On a laptop without a GPU, install the pins minus the CUDA-only packages to edit code, import modules and query W&B:

```bash
python3.11 -m venv .venv
grep -v -E '^(--extra-index-url|nvidia-|triton|bitsandbytes|torch|torchvision)' requirements/cluster.txt > /tmp/req-local.txt
.venv/bin/pip install torch==2.9.1 torchvision==0.24.1 -r /tmp/req-local.txt
.venv/bin/python -m mri_vlm.environment
```

The environment check reports that CUDA is unavailable, which is expected without a GPU.
