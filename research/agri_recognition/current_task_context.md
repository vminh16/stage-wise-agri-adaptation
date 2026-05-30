# Current Task Context

Date: 2026-05-27
Workspace: C:\Users\USER\Desktop\SWAT

## Project Context

The project is an agricultural folder-level product recognition study on the local dataset `data/tlu-states` (30 folder classes, 6,325 images). We have successfully implemented a unified 2-stage adaptation baseline (Stage 1 visual encoder adaptation, Stage 2 balanced probing) without external retrieval dependency.

## Current Progress & Status

1. **Clean Flat Layout established:**
   - `/datasets/` for dataloader and metadata handling.
   - `/artifacts/` for manifests, splits, results, curves, checkpoints.
   - `/experiments/` for CLI training/adaptation scripts.
   - `/tests/` for independent unit tests.

2. **Dataloader & Splits Complete:**
   - `datasets/tlu_states_manifest.py` scans images, outputs deterministic manifest CSV.
   - `datasets/tlu_states_splits.py` partitions dataset stratified into Train (70%), Val (15%), Test (15%).
   - `datasets/tlu_states_dataset.py` reads local CSV splits, loads RGB images (including HEIC), tokenizes prompts.

3. **CLIP 2-Stage Baseline Adaptation Script Complete:**
   - `experiments/clip_baseline_2stage.py` implements Domain Adaptation (CutMix, Balanced Softmax, FP16/AMP, WiSE-FT, Tau normalization) followed by Stage 2 Balanced Few-Shot Probing.
   - Outputs highly detailed scientific metrics, confusion matrices (CSV and heatmap), and loss curves.

4. **Surgical Verification & Code Audit:**
   - Run unit tests in `swat` conda env successfully: `Ran 8 tests. OK`.
   - Performed thorough audit of codebase to ensure no potential bugs exist.
   - Fixed a potential `NameError` in `utils/extras.py` by replacing missing import `InterpolationMode.BICUBIC` with PIL's `Image.BICUBIC` (fully supported).

5. **Baseline Audit on 2026-05-28:**
   - Main CLIP baseline result was verified from `artifacts/results/clip_baseline/confusion_matrix.csv`.
   - Folder-level top-1 accuracy is 63.0526% (599/950), balanced accuracy is 38.0434%, and macro-F1 is 33.4809%.
   - Product-level accuracy after mapping predicted folder labels back to product groups is 99.7895% (948/950).
   - The hard unresolved task is origin/folder discrimination inside the same product group, not product recognition itself.
   - Full audit report: `docs/report/baseline_audit_2026-05-28.md`.

## Safety & Style Compliance

- Absolute compliance with Andrej Karpathy's coding philosophy (surgical edits, simplicity first, target scope only).
- Non-interactive validation and Headless Matplotlib configuration.
- Real results stored under `/artifacts/results/clip_baseline_smoke/`.
