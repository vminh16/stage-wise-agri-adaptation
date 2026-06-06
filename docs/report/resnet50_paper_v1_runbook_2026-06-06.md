# ResNet50 Paper-v1 Runbook

Date: 2026-06-06

## Objective

Add a classical supervised CNN baseline for the agricultural product
recognition study. ResNet50 is used for RQ1 model comparison and for checking
whether the SWAT-inspired two-stage recipe transfers beyond CLIP/DINOv3.

## Model

- Backbone: `torchvision.models.resnet50`
- Weights: `ResNet50_Weights.IMAGENET1K_V2`
- Feature dimension: 2048, extracted by replacing the original `fc` with
  `nn.Identity`
- Preprocessing: official `IMAGENET1K_V2.transforms()` preset
- Source image loader: bound the decoded source image to max side `2048`
  before RGB conversion, then apply the official ResNet50 transform. This avoids
  local RAM spikes on high-resolution phone images.

## Phases

1. Phase 0: frozen ResNet50 features plus validation-selected balanced logistic
   regression linear probe.
2. Stage 1: full ResNet50 fine-tuning on the long-tailed train split.
3. Stage 2: freeze the adapted encoder and retrain only the linear classifier on
   a balanced 16-shot/class subset.

## Default Training Configuration

- Seeds: `42 43 44 45 46`
- Epochs: Stage 1 = 10, Stage 2 = 20
- Batch size: 32, eval batch size: 64
- Loss: `BalancedSoftmax`
- Optimizers: AdamW and optional Muon
- Learning rates: backbone `1e-5`, classifier `1e-3`, Stage 2 `1e-3`
- Weight decay: `1e-2`
- CutMix: disabled by default for a cleaner baseline
- Max source side before RGB conversion: `2048`
- Checkpoints: disabled by default to save local disk space

## Run Commands

Smoke test:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_resnet50_default_experiments.ps1 -Smoke
```

Smoke artifacts are written to `paper_v1_resnet50_*_smoke` directories.

Full run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_resnet50_default_experiments.ps1
```

Full-run artifact suffix is based on the number of requested seeds, for example
`5seed` for the default five-seed run.

Manual single-seed run:

```powershell
& "$env:USERPROFILE\anaconda3\envs\swat\python.exe" experiments\resnet50_baseline_2stage.py `
  --output-dir artifacts\results\resnet50_single_seed_smoke `
  --seed 42 `
  --epochs 1 `
  --stage2-epochs 1 `
  --bsz 8 `
  --eval-bsz 16 `
  --num-workers 0 `
  --optim AdamW `
  --max-source-side 2048 `
  --no-cutmix
```

CMD smoke command without activating conda:

```cmd
C:\Users\USER\anaconda3\envs\swat\python.exe experiments\run_multi_seeds.py --script experiments\resnet50_baseline_2stage.py --metric-schema resnet50 --checkpoint-policy none --seeds 42 --output-dir artifacts\results\paper_v1_resnet50_adamw_smoke --epochs 1 --stage2-epochs 1 --bsz 8 --eval-bsz 16 --num-workers 0 --lr-backbone 1e-5 --lr-classifier 1e-3 --stage2-lr 1e-3 --wd 1e-2 --shots 16 --loss-name BalancedSoftmax --max-source-side 2048 --no-cutmix --optim AdamW
```

## Expected Artifacts

For each seed directory:

- `config.json`
- `metrics.json`
- `linear_probe_confusion_matrix.csv`
- `stage1_confusion_matrix.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `stage1_loss_curve.png`

For each multi-seed root:

- `experiment_manifest.json`
- `split_metadata_snapshot.json`
- `summary_5_seeds.json`
- `logs/seed_*.log`

## Interpretation Rule

ResNet50 should be treated as a baseline/ablation, not as the central proposed
method. If Stage 2 improves ResNet50, the two-stage recipe has broader evidence.
If Stage 2 does not improve ResNet50, the result is still useful because it
shows that the benefit is representation-dependent rather than universal.

## Sources

- TorchVision ResNet50 model API:
  https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html
- PyTorch transfer learning tutorial:
  https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- Balanced Softmax paper:
  https://proceedings.neurips.cc/paper/2020/hash/2ba61cc3a8f44143e1f2f13b2b729ab3-Abstract.html
