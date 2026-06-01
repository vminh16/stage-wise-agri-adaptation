# Paper-v1 Experiment Runbook

Updated: 2026-05-31

## 1. Scope

This runbook executes the leakage-clean CLIP recognition baseline on the
24-class TLU States protocol. It does not overwrite exploratory results created
with the previous contaminated split.

The primary comparison is:

1. CLIP baseline with AdamW.
2. CLIP baseline with the repository's custom Muon implementation.

Each primary configuration uses seeds `42 43 44 45 46`.

## 2. Preconditions

Use the project environment:

```powershell
conda activate swat
```

Verify the paper-v1 split exists:

```powershell
Get-ChildItem artifacts\splits
```

Expected split files:

```text
split_metadata.json
train.csv
val.csv
test.csv
```

## 3. Artifact Isolation Contract

`experiments/run_multi_seeds.py` creates:

```text
<output-dir>/
|-- experiment_manifest.json
|-- split_metadata_snapshot.json
|-- logs/
|   `-- seed_<seed>.log
|-- seed_<seed>/
|   |-- config.json
|   |-- metrics.json
|   `-- plots and matrices
`-- summary_<seed-count>_seeds.json
```

The runner refuses a non-empty output directory unless `--resume` is supplied.
Resume is allowed only when script, seeds, forwarded arguments, checkpoint
policy, and split provenance still match the original manifest.

For the five-seed comparisons, use `--checkpoint-policy none`. This preserves
metrics, logs, plots, matrices, configuration, and provenance while avoiding
large checkpoint files. Save a representative Stage 2 checkpoint after the
comparison if a deployment artifact is needed.

## 4. Smoke Run

Run one short AdamW experiment before launching the sweeps:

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

Inspect:

```powershell
Get-Content artifacts\results\paper_v1_smoke_adamw_seed42\summary_1_seeds.json
```

Use a new output directory if the smoke run is repeated.

## 5. Main Comparison Runs

AdamW:

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe experiments\run_multi_seeds.py `
  --output-dir artifacts\results\paper_v1_clip_adamw_5seed `
  --checkpoint-policy none `
  --seeds 42 43 44 45 46 `
  --optim AdamW `
  --bsz 16
```

Custom Muon:

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe experiments\run_multi_seeds.py `
  --output-dir artifacts\results\paper_v1_clip_muon_custom_5seed `
  --checkpoint-policy none `
  --seeds 42 43 44 45 46 `
  --optim Muon `
  --bsz 16
```

If a run is interrupted, repeat the exact command with `--resume`. Do not use
`--resume` after changing optimizer, seed list, split, or hyperparameters.

## 6. Optional Representative Checkpoint

After selecting a representative seed, run that seed into a new directory:

```powershell
C:\Users\USER\anaconda3\envs\swat\python.exe experiments\clip_baseline_2stage.py `
  --output-dir artifacts\results\paper_v1_clip_adamw_seed42_checkpoint `
  --checkpoint-policy stage2 `
  --seed 42 `
  --optim AdamW `
  --bsz 16
```

Choose the optimizer and seed from the completed comparison rather than
assuming AdamW seed `42` is the final deployment model.

## 7. Reporting Boundary

Use the generated summary files for mean and sample standard deviation. Keep
the following caveats explicit in the paper:

1. The Muon branch is the repository's custom Muon implementation.
2. Automatic dHash grouping blocks conservative near-duplicate leakage, but a
   manual source or burst review is still required before final release.
3. The reported inference latency is synchronized full-test-loader wall-clock
   time. A separate deployment benchmark is required for practical prediction
   claims.
