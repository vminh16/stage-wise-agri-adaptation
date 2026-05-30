# Current Task Context

Date: 2026-05-30
Workspace: C:\Users\USER\Desktop\SWAT

## Project Context

The project is an agricultural folder-level product recognition study on the local dataset `data/tlu-states` (30 folder classes, 6,325 images). We have successfully implemented a unified 2-stage adaptation baseline (Stage 1 visual encoder adaptation, Stage 2 balanced probing) without external retrieval dependency. We resolved overlapping concepts by merging duplicate Chinese and Vietnamese label folders, reducing unique classes from 30 to 24.

## Current Progress & Status

1. **Clean Flat Layout established:**
   - `/datasets/` for dataloader and metadata handling.
   - `/artifacts/` for manifests, splits, results, curves, checkpoints.
   - `/experiments/` for CLI training/adaptation scripts.
   - `/tests/` for independent unit tests.

2. **Gộp nhãn (Label Normalization) Completed:**
   - 30 classes successfully merged into exactly **24 classes** to resolve semantic and visual overlapping.
   - All 9 unit tests passed successfully (`OK`).
   - Manifest and splits (Train 4429, Val 948, Test 948) regenerated perfectly.

3. **Multi-Seed Experiment Coordination Complete:**
   - `experiments/run_multi_seeds.py` created and tested successfully.
   - Executed a full 5-seed experiment (seeds 42, 43, 44, 45, 46) on the clean 24-class dataset.
   - Obtained highly competitive scientific stats: Top-1 Accuracy of **67.36% ± 2.05%** and Balanced Accuracy of **49.67% ± 2.92%**.

4. **Scientific Documentation Generated:**
   - `multi_seed_clip_baseline_report.md` generated directly in the artifacts directory.
   - `walkthrough.md` updated with the multi-seed evaluation results.

## Next Steps

1.  **DINOv3 visual backbone integration (`experiments/dinov3_baseline_2stage.py`):**
    - Adapt the DINOv3 visual backbone to further resolve fine-grained origin variations.
2.  **Muon Optimizer integration:**
    - Deploy Muon optimizer to accelerate hidden weight adaptations and compare against AdamW.
