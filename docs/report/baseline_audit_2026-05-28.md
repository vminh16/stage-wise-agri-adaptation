# Baseline Audit Report - CLIP 2-Stage

Date: 2026-05-28

## Scope

This audit evaluates the first executed CLIP 2-stage baseline for the
30-class folder-level agricultural recognition task on `data/tlu-states`.

Local evidence inspected:

- `datasets/tlu_states_manifest.py`
- `datasets/tlu_states_splits.py`
- `datasets/tlu_states_dataset.py`
- `experiments/clip_baseline_2stage.py`
- `artifacts/tlu_states_manifest.csv`
- `artifacts/splits/{train,val,test}.csv`
- `artifacts/results/clip_baseline/*`
- `artifacts/results/clip_baseline_smoke/*`
- `docs/report/clip_baseline_evaluation_report.md`

## Verified Dataset And Split Integrity

Manifest:

- total images: 6,325
- folder-level classes: 30
- products: apple 1,874; grape 1,231; orange 580; potato 2,322; strawberry 318
- image extensions: `.jpg` 6,147; `.jpeg` 108; `.heic` 51; `.png` 19

Splits:

- train: 4,425 images, 30 classes
- validation: 950 images, 30 classes
- test: 950 images, 30 classes
- train/val/test overlap: 0 paths
- split union equals manifest: yes
- test support per class ranges from 6 to 225 images

The split is valid for a first baseline. Per-class estimates for small classes
are noisy because several classes have only 6-8 test samples.

## Verified Baseline Results

Main run: `artifacts/results/clip_baseline`

Configuration:

- model: `vitb32_clip`
- epochs: 5
- stage2 epochs: 10
- batch size: 16
- optimizer: AdamW
- loss: BalancedSoftmax in Stage 1
- CutMix: enabled
- WiSE-FT: enabled with alpha 0.5
- Tau normalization: enabled with tau 0.6
- seed: 42

Metrics recomputed from `confusion_matrix.csv`:

| Metric | Value |
| --- | ---: |
| Test images | 950 |
| Correct folder predictions | 599 |
| Folder-level top-1 accuracy | 63.0526% |
| Balanced accuracy | 38.0434% |
| Macro-F1 | 33.4809% |

These values exactly match `metrics.json`.

## Product-Level Interpretation

When the 30 folder predictions are mapped back to five product groups:

| Metric | Value |
| --- | ---: |
| Product-level accuracy from folder predictions | 99.7895% |
| Product-level correct predictions | 948 / 950 |
| Different-product errors | 2 / 950 |
| Same-product but wrong-folder errors | 349 / 950 |

Interpretation:

- The baseline almost perfectly recognizes the product type.
- The actual hard task is not apple/grape/orange/potato/strawberry recognition.
- The hard task is distinguishing folder-level origin/product labels inside the
  same product group.

## Per-Class Failure Pattern

Nine classes have zero recall in the main run:

- `america_orange`
- `china-strawberry`
- `china_grape`
- `chinese_grape`
- `chinese_orange`
- `japan_grape`
- `korea_orange`
- `southafrica_grape`
- `vietnamese_grape`

Top same-product confusions:

- `newzealand_apple` -> `japan_apple`: 55
- `america_apple` -> `japan_apple`: 22
- `newzealand_apple` -> `america_apple`: 19
- `china-strawberry` -> `dalat-strawberry`: 19
- `korea_grape` -> `america_grape`: 14
- `america_grape` -> `korea_grape`: 14
- `southafrica_grape` -> `america_grape`: 12

This confirms that the model is product-aware but origin/folder-weak.

## Code-Level Assessment

Strong points:

- The manifest builder uses deterministic class ids.
- Split generation is stratified by folder label.
- The dataset loader reads local split CSV files and supports HEIC through
  `pillow-heif`.
- The baseline records config, metrics, confusion matrix, plots, and checkpoints.
- Metrics are reproducible from the confusion matrix.

Risks:

- Only one random seed is reported for the main run.
- Stage 1 uses CLIP eval preprocessing; there is no random crop/flip before
  CutMix.
- Stage 2 uses a fixed 16-shot balanced subset; this is useful, but must be
  ablated against full-train linear probing and zero-shot-only evaluation.
- WiSE-FT alpha and tau are fixed, not selected through a documented validation
  sweep.
- Several class test supports are very small, so per-class recall can change
  sharply across seeds.
- The current narrative in `clip_baseline_evaluation_report.md` overstates the
  result as a breakthrough. The verified evidence supports "promising first
  baseline", not a final scientific claim.

## Environment Verification

`conda run -n swat python -m unittest discover -v` passes 8 tests.

Verified `swat` env:

- Python: `C:\Users\USER\anaconda3\envs\swat\python.exe`
- Python version: 3.11.15
- PyTorch: 2.7.1+cu118
- CUDA available: yes
- torchvision: 0.22.1+cu118
- OpenCLIP: 3.3.0
- OpenAI CLIP package: 1.0
- pillow-heif: 1.3.0

The default shell `python` is not suitable for this project because it resolves
to base Anaconda and lacks key packages such as `torchvision`, `clip`, and
`open_clip`.

## Feasibility Judgment

The baseline is feasible as Stage 1 evidence, but it is not enough for a paper
claim yet.

Use this result as:

- a validated CLIP-first baseline;
- proof that the pipeline can train and evaluate the local dataset;
- evidence that product recognition is almost solved by visual foundation
  features;
- evidence that folder-level origin/product recognition remains unsolved.

Do not yet use it as:

- final state-of-the-art result;
- proof that the 2-stage adaptation method is superior;
- proof that DINOv3 or Muon is needed;
- a final practical deployment result.

## Required Next Steps

1. Run seed sweep for the current CLIP 2-stage baseline.
2. Add explicit baselines: CLIP zero-shot only, frozen CLIP linear probe,
   full-train CLIP fine-tune without Stage 2, and Stage 2-only linear probe.
3. Add product-level and folder-level metrics in the official result table.
4. Run ablations for CutMix, BalancedSoftmax, WiSE-FT, tau normalization, and
   16-shot balanced probing.
5. Add DINOv3 frozen-feature linear probing as the next model comparison.
6. Re-evaluate the research framing: if the paper claims product recognition,
   product-level accuracy is already 99.79%; if the paper claims folder-level
   recognition, 63.05% / 38.04% balanced accuracy is the honest baseline.
