# Agricultural Product Recognition

This repository is being refactored from the original SWAT codebase into a
recognition-focused research project for the `data/tlu-states` agricultural
dataset.

The current research direction is:

- use CLIP/OpenCLIP first;
- keep DINOv3 and CLIP-DINO hybrid experiments for later stages;
- use AdamW as the default optimizer;
- replace retrieval-augmented few-shot training with folder-level image
  recognition;
- use 24 canonical origin-product labels after merging six semantic alias pairs.

## Current Dataset Decision

Stage 1 uses 24 canonical origin-product labels. The 30 raw folders remain
available as provenance metadata and for a later data-cleaning ablation.
Product-level labels (`apple`, `grape`, `orange`, `potato`, `strawberry`) are
analysis metadata, not the primary training target.

The paper-v1 split is content-aware:

- exact duplicates are collapsed by SHA-256;
- conflicting labels for the same SHA-256 are excluded and reported;
- same-label images connected by perceptual dHash distance `<= 1` are assigned
  atomically to one split;
- generated metadata is saved to `artifacts/splits/split_metadata.json`.

Regenerate the manifest and split with:

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe datasets\tlu_states_manifest.py --root data\tlu-states --output artifacts\tlu_states_manifest.csv
C:\Users\USER\anaconda3\envs\swat\python.exe datasets\tlu_states_splits.py --manifest artifacts\tlu_states_manifest.csv --output-dir artifacts\splits --seed 42 --perceptual-hamming-threshold 1
```

## Paper-v1 Experiment Runs

The paper-v1 runner creates a new isolated artifact directory, snapshots the
split provenance, writes one log per seed, and refuses to overwrite an existing
result directory. Run a one-seed smoke experiment before the full sweeps:

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe experiments\run_multi_seeds.py `
  --output-dir artifacts\results\paper_v1_smoke_adamw_seed42 `
  --checkpoint-policy none `
  --seeds 42 `
  --optim AdamW `
  --bsz 16 `
  --epochs 1 `
  --stage2-epochs 1
```

Run the main AdamW and custom Muon comparisons into different directories:

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe experiments\run_multi_seeds.py `
  --output-dir artifacts\results\paper_v1_clip_adamw_5seed `
  --checkpoint-policy none `
  --seeds 42 43 44 45 46 `
  --optim AdamW `
  --bsz 16

C:\Users\USER\anaconda3\envs\swat\python.exe experiments\run_multi_seeds.py `
  --output-dir artifacts\results\paper_v1_clip_muon_custom_5seed `
  --checkpoint-policy none `
  --seeds 42 43 44 45 46 `
  --optim Muon `
  --bsz 16
```

Use `--resume` with the same command only when continuing an interrupted run.
The runner verifies that experiment provenance has not changed before skipping
completed seeds.

Detailed operating notes are in:

```text
docs/report/paper_v1_experiment_runbook_2026-05-31.md
```

EDA artifacts are stored in:

```text
research/agri_recognition/eda/outputs/
```

Primary notebook:

```text
research/agri_recognition/eda/tlu_states_dataset_eda.ipynb
```

## Environment

The intended Conda environment name is `swat`. It must contain Python before
installing Python packages:

```powershell
conda activate swat
python -m pip install -U pip
python -m pip install -r requirements.txt
```

If `conda run -n swat python` resolves to a Python outside the Conda env, the
env is incomplete and should be recreated or initialized with Python.

## Kept From Original SWAT

The following files are retained as reusable reference code:

- `main.py`
- `testing.py`
- `utils/`

They are not yet the clean Stage 1 entrypoint. The next implementation step is
to extend the focused CLIP baseline with controlled comparison and ablation
experiments while reusing only the needed model, optimizer, loss, logging,
transform, and evaluation patterns.

## Removed From Original SWAT

LAION retrieval code, paper plotting scripts, batch shell scripts, backup upload
scripts, old benchmark dataset preparation scripts, and old SWAT dataset/env
documentation were removed to avoid confusing this project with the original
retrieval-augmented few-shot workflow.
