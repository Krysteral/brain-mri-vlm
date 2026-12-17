# Faster SmolVLM inference for brain MRI

COMS 6998 High Performance Machine Learning · Fall 2026 · Team 32

[Final report (PDF)](deliverables/Team32_HPML_Final_Report.pdf) · [Presentation (PPTX)](deliverables/Team32_HPML_Final_Presentation.pptx) · [W&B results dashboard](https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm/reports/Brain-MRI-VLM:-inference-results--VmlldzoxODQzNzM1OA==?accessToken=ehlcej2qtfaut6ai4c2o3zlhwro1tqzfr6pv1i7jj6yj7879zflv89a1ihr43kse)

We measured how image size, label scoring and weight precision affect SmolVLM-500M-Instruct on four-class brain MRI classification. The labels are glioma, meningioma, no tumor and pituitary.

## Results

On one RTX A6000 with four images per batch, switching from 2,048 px greedy generation to 1,024 px label scoring gave a **3.45× speedup**. Test macro-F1 fell by 0.0141, within the project's 0.02 tolerance.

| Merged FP16 setting | Mean batch time | Images/s | Peak allocation | Validation macro-F1 | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 px, greedy | 1,424.63 ms | 2.81 | 2.776 GiB | 0.8563 | 0.7972 |
| 1,024 px, greedy | 478.85 ms | 8.35 | 1.504 GiB | 0.8591 | 0.7831 |
| 1,024 px, label scoring | 413.50 ms | 9.67 | 1.504 GiB | 0.8591 | 0.7831 |

[Job 14397905](experiments/12-combined/summary.json) timed all three settings in one allocation. Each used 50 measured batches after 10 warm-ups for each of three seeds. [Job 14397907](experiments/13-final-evaluation/summary.json) evaluated the frozen configurations on 1,600 held-out images. The two 1,024 px methods agreed on every test label. Unknown patient identities limit claims of independence across splits.

### ResNet-18 reference

[Job 14472150](experiments/14-resnet18-benchmark/summary.json) measured the [epoch 5 classifier](experiments/11-resnet18/summary.json) on an RTX A6000. Each batch included reading four scans, resizing them to 224 × 224, running the FP32 model and returning four labels to the CPU.

| Mean batch time | Median | 95th percentile | Images/s | Peak GPU allocation | Validation macro-F1 | Test macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 21.17 ms | 20.02 ms | 27.46 ms | 188.97 | 0.077 GiB (79.2 MiB) | 0.9694 | 0.9038 |

The [150 measured batches](experiments/14-resnet18-benchmark/runs/14472150/timings.jsonl) used the same scans in the same order as the SmolVLM benchmark. The jobs ran on separate nodes, so the speedup column in `timing.csv` stays blank for ResNet-18. The F1 scores come from the original validation and held-out evaluations.

## Quickstart

From the repository root, run the following with Python 3.11. It reads the saved timings and predictions and writes CSV tables to `outputs/report/`. It needs no GPU, model download or account.

```bash
python3 scripts/reproduce.py
```

To also rebuild the profiler timeline and stage plot and extract the two original example images embedded in the slides, use a separate plotting environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/figures.txt
.venv/bin/python scripts/reproduce.py --figures
```

The [run selection](configs/report.json) and [frozen split counts](configs/split-summary.json) provide inputs to the [table](src/report.py) and [figure](src/figures.py) scripts. [Experiments](experiments/) contains the original configurations, Slurm launchers, traces, logs and predictions. [Model and data code](mri_vlm/) runs from the repository root.

## Data and checkpoints

- [Brain Tumor MRI Dataset, version 2](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2) by Masoud Nickparvar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The frozen split has 3,279 training, 579 validation and 1,600 test images, with 1,742 excluded.
- [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/tree/753c1752602b5e739af7a7fa6947a635051897a3) at the recorded revision.
- [Split manifests](https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm/artifacts/dataset-manifests/brain-mri-manifests/v2) and [LoRA checkpoints with the merged FP16 model](https://forge.coreweave.com/wandb/coms6998-team32-fall2026/brain-mri-vlm/artifacts/model/lora-finetune-13927137-checkpoints/v0) on W&B. Downloading the artifacts requires team access. The quickstart works offline.

## Experiment setup

[requirements.txt](requirements.txt) loads the [exact cluster pins](requirements/cluster.txt) for Python 3.11.18 and CUDA 12.6. Training the [ResNet-18 reference](experiments/11-resnet18/summary.json) used [Apple MPS with Python 3.11.17](requirements/resnet-mps.txt). Use separate environments for the GPU experiments, the MPS reference and plotting.

<details>
<summary>Cluster setup, data restoration and experiment commands</summary>

### Environment on Insomnia

Start a compute allocation with your own UNI and work root.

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

Create the environment once.

```bash
git clone https://github.com/oowenn/brain-mri-vlm.git "$MRI_WORK/brain-mri-vlm"
cd "$MRI_WORK/brain-mri-vlm"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create --yes --override-channels --channel conda-forge \
  --prefix "$MRI_CONDA_ENV" python=3.11.18 pip
conda activate "$MRI_CONDA_ENV"
python -m pip install -r requirements.txt
python -m pip check
mkdir -p logs wandb
```

The recorded environment passed the cluster checks. A clean reinstall on Insomnia is still unverified.

After reconnecting, repeat the exports, activate the environment and return to the checkout.

### Data and model

Restore the frozen split manifests. Log in with your own W&B account on the team `coms6998-team32-fall2026`.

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

The launchers load `checkpoints/lora-finetune/13927137/merged-fp16` by default. Set `MRI_MERGED_MODEL` to use another folder.

Keep source images, weights, credentials and W&B caches out of Git.

### Run an experiment

Submit from the checkout on the login node. Each launcher activates the environment, snapshots the tracked source into its run folder, and records package checks and the GPU identity.

```bash
export MRI_WORK="/insomnia001/depts/edu/users/$USER"
cd "$MRI_WORK/brain-mri-vlm"
export MRI_CONDA_ENV="$MRI_WORK/envs/smolmri"
export WANDB_BASE_URL="https://api.forge.coreweave.com"
mkdir -p logs
sbatch experiments/03-precision-check/run.sbatch
```

To upload a completed precision check, set `JOB_ID` to its Slurm ID and run the matching publisher.

```bash
MRI_RUN_DIR=experiments/03-precision-check/runs/${JOB_ID:?} \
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
| ResNet-18 validation timing and memory | `experiments/14-resnet18-benchmark/run.sbatch` | `mri_vlm.experiments.resnet18.benchmark` |
| Clean-room install from the pins | `experiments/00-fresh-install/run.sbatch` | (shell checks, then `mri_vlm.inference.evaluate`) |

Commit changes before submitting. The Slurm launchers archive the source used for each run. The quantization, combined, final evaluation and ResNet-18 benchmark jobs save it as `source.tar` alongside the Git revision.

GPU entry points require a Slurm allocation and the RTX A6000 named in `experiments/03-precision-check/config.json`. Another GPU needs its own recorded configuration, and its timings are not comparable with the A6000 runs. Don't set `SLURM_JOB_ID` by hand to bypass the check.

### Validation and final evaluation

The team completed the held-out evaluation in [job 14397907](experiments/13-final-evaluation/runs/14397907/). For reporting, use the [saved test metrics](experiments/13-final-evaluation/summary.json) and [matched validation timings](experiments/12-combined/summary.json). You can check the saved predictions against the frozen manifests without running inference again.

```bash
python -m mri_vlm.experiments.final_evaluation.verify --run-dir experiments/13-final-evaluation/runs/14397907
```

#### Time the saved ResNet-18 classifier

On Insomnia, point `MRI_RESNET` at the [selected epoch 5 checkpoint](experiments/11-resnet18/runs/local-mps-20261213/run.json). The weights are external. The launcher checks their SHA-256 and the validation manifest before timing. Use the archived checkpoint to reproduce this run. Training again can produce different weights.

```bash
export MRI_RESNET="$PWD/checkpoints/resnet18/local-mps-20261213.pt"
sbatch experiments/14-resnet18-benchmark/run.sbatch
```

This job uses the classifier's original 224 × 224 inputs and FP32 weights. It replays the [SmolVLM validation batches](experiments/12-combined/runs/14397905/) in order on one RTX A6000 with four CPU threads. Seeds 42, 43 and 44 each have 10 warm-up batches and 50 measured batches of four. Batches reuse images, giving 600 measured image visits across 305 distinct validation scans.

The timer runs from reading the files to returning four labels on the CPU, with CUDA synchronization at both ends. Peak memory is the maximum PyTorch allocation across measured batches, including the resident model. The run checks every predicted label against the saved validation predictions. It writes `timings.jsonl`, `summary.json` and environment records to `experiments/14-resnet18-benchmark/runs/<job-id>/`.

#### Reproducing the study

Run each three-way comparison in a single A6000 allocation. The order rotates across seeds 42, 43 and 44. Each variant gets 150 measured batches, a separate five-stage profile and all 579 validation images. The combined benchmark measures the full change from 2,048 px generation to 1,024 px label scoring directly. Use only the uninstrumented timings for speedups.

```bash
sbatch experiments/10-quantization/run.sbatch
sbatch experiments/12-combined/run.sbatch
```

For a new ResNet-18 reference, install `requirements/resnet-mps.txt` on the Mac and use a fresh run ID. The first run downloads the ImageNet weights. The archived run used Apple MPS. Use `--device cuda` on an allocated GPU. Keep the selected weights outside Git and use the same file for verification and test.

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

</details>

## Team

| Member | Project area listed in the presentation |
| --- | --- |
| Owen Shi | Data audit and split manifests |
| Chengshun Tan | Timing, profiling and final evaluation |
| Ai Hsiao | LoRA and quantization (proposed role) |
| Trung Kien Giang | Label scoring, tracking and installation |

## License

The team's original code is available under the [MIT License](LICENSE). The dataset, models and third-party code retain their own licenses.

## AI Use Disclosure

The following text matches Appendix B. Its commit credits refer to the earlier repository history.

OpenAI Codex assisted with planning, coding, debugging, running experiments, checking results and preparing figures. It drafted and revised the report, performance analysis, slides and speaker notes using project documents and archived outputs. Git commits credit Claude on label scoring and reproducibility. Claude also audited the numbers. Antigravity checked the report and slides against prior drafts and course instructions.
