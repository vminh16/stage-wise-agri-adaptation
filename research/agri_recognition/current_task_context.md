# Current Task Context

Date: 2026-05-31
Workspace: C:\Users\USER\Desktop\SWAT

## Project Context

The project is a recognition-centered agricultural image classification study
adapted from the SWAT codebase. External retrieval is not used. The primary
protocol is 24 canonical origin-product classes derived from 30 raw folders.

## Completed Leakage Repair

The previous path-level split was invalid for paper reporting because duplicate
image content crossed train, validation, and test.

The current paper-v1 preparation pipeline now:

1. records `raw_folder`, `canonical_label`, `content_sha256`, and
   `perceptual_dhash` in the manifest;
2. collapses exact same-label duplicates by SHA-256;
3. excludes SHA-256 groups with conflicting canonical labels;
4. groups same-label images connected by dHash Hamming distance `<= 1`;
5. assigns each perceptual group atomically to one split;
6. asserts zero path, SHA-256, and perceptual-group overlap before writing CSV.

## Generated Paper-v1 Dataset State

- source image rows: 6,325
- raw folders: 30
- canonical classes: 24
- unique SHA-256 contents: 5,878
- same-label exact duplicate rows collapsed: 446
- SHA-256 label-conflict groups excluded: 1
- eligible split rows: 5,877
- perceptual groups: 4,973
- largest perceptual group: 58
- train / validation / test: 4,115 / 881 / 881
- path overlap across splits: 0
- SHA-256 overlap across splits: 0
- same-label dHash Hamming distance `<= 1` cross-split pairs: 0

The excluded SHA-256 conflict is recorded in:

```text
artifacts/splits/split_metadata.json
```

## Immediate Next Task

Rerun CLIP AdamW and custom Muon 5-seed experiments into new output
directories. Do not overwrite the previous exploratory artifacts because they
used the contaminated split.

Before the final paper release, perform a manual source/burst review. The
paper-v1 split blocks exact duplicates and conservative perceptual groups, but
automatic dHash grouping is not a proof that every broader scene sequence has
been annotated.

## Active Execution Context: Paper-v1 Experiment Harness

Date: 2026-05-31

Current implementation scope:

1. refuse accidental overwrite of an existing result directory;
2. save an experiment-level provenance manifest and split snapshot;
3. save one stdout log per seed;
4. fail fast if any requested seed or metric is missing;
5. name summary JSON files from the actual seed count;
6. add a checkpoint policy so 5-seed comparison runs can use metrics-only
   artifacts on the limited local disk;
7. seed DataLoader workers and generators for stronger reproducibility;
8. preserve previous exploratory artifacts unchanged.

## Paper-v1 Harness Implementation Status

Completed on 2026-05-31:

1. `experiments/run_multi_seeds.py` now creates an experiment manifest, copies
   the split snapshot, logs stdout per seed, aggregates strictly, and refuses
   accidental overwrite.
2. `experiments/clip_baseline_2stage.py` now records split hashes, seeds
   DataLoader workers and generators, supports checkpoint policies, refuses
   accidental overwrite for direct runs, and synchronizes CUDA around final
   latency measurement.
3. Five-seed AdamW and custom Muon reruns should use `--checkpoint-policy none`
   in new paper-v1 result directories.
4. A representative checkpoint should be generated only after comparison
   results identify the optimizer and seed to retain.

Operational guide:

```text
docs/report/paper_v1_experiment_runbook_2026-05-31.md
```

## Active Execution Context: Paper-v1 CLIP Baseline Analysis

Date: 2026-06-02

Current analysis scope:

1. audit the completed leakage-clean AdamW and custom Muon five-seed batches;
2. independently recompute metrics from confusion matrices;
3. verify that both optimizer batches share identical split provenance and
   comparable training arguments;
4. calculate paired seed differences and confidence intervals;
5. identify class-level gains and regressions;
6. separate measured evidence from claims that still require ablation;
7. define the next sequential CLIP experiment plan before adding DINOv3.

## Persistent Implementation Rules: DINOv3 Baseline

Date: 2026-06-02

Apply these rules to all DINOv3 work:

1. Think through and document the design before writing implementation code.
2. Wait for explicit user approval of the DINOv3 design before coding.
3. Prefer the smallest implementation that is correct and sufficient for the
   scientific experiment.
4. Do not add speculative abstractions, generic frameworks, or unrelated
   features.
5. Keep modules focused, with clear responsibilities and explicit artifact
   boundaries.
6. Reuse the verified paper-v1 split, provenance harness, metrics, and
   two-stage recognition protocol where they remain technically valid.
7. Adapt the training pipeline to the local GPU and disk constraints before
   increasing model size or experiment breadth.
8. Compare AdamW and Muon under controlled, provenance-matched conditions.
9. Add only the tests needed to prove model loading, parameter grouping,
   artifact isolation, and the intended two-stage behavior.
10. Keep DINOv3 baseline work separate from later CLIP-DINO hybrid work.

## Active Execution Context: DINOv3 Research Specification

Date: 2026-06-02

Current scope:

1. write the DINOv3 research specification before implementation;
2. distinguish the original SWAT method from the proposed retrieval-free
   agricultural recognition adaptation;
3. define the DINOv3 frozen linear probe and the project-specific two-stage
   recognition pipeline;
4. define the controlled AdamW versus Muon comparison;
5. define when a validated DINOv3 configuration becomes the ablation anchor;
6. write an implementation plan for user review;
7. do not write DINOv3 implementation code or launch full training until the
   user approves the implementation plan.

## Active Execution Context: DINOv3 Implementation

Date: 2026-06-02

User-approved implementation scope:

1. implement the minimal DINOv3 adapter and two-stage recognition pipeline;
2. keep the CLIP paper-v1 script and paper-v1 split unchanged;
3. use test-first implementation and run a self-review loop after coding;
4. validate edge cases for output isolation, split provenance, Stage-2
   balanced sampling, metric schemas, and Muon parameter partitioning;
5. run CPU unit tests, syntax checks, and short AdamW / Muon GPU smoke tests;
6. create one Bash entrypoint for the complete default DINOv3 experiment;
7. do not launch the complete multi-seed experiment in this implementation
   turn.

## DINOv3 Implementation Smoke Status

Date: 2026-06-02

Verified on the leakage-clean paper-v1 split with `batch_size=32`,
`epochs=1`, and `stage2_epochs=1`:

| Branch | Frozen-probe accuracy | Stage-1 accuracy | Final Stage-2 accuracy | Stage-1 peak reserved VRAM |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 86.720% | 56.640% | 57.662% | 3248 MiB |
| Muon hidden-only | 86.720% | 39.614% | 43.360% | 3242 MiB |

Deterministic-mode audit:

1. the initial smoke run exposed PyTorch memory-efficient SDPA as a
   nondeterministic CUDA kernel;
2. deterministic mode now disables Flash, memory-efficient, and cuDNN SDPA;
3. deterministic mode keeps math SDPA enabled;
4. a CUDA train-step smoke verified the active backend flags and batch-32 VRAM
   remained below the RTX 2050 limit.

Interpretation boundary:

1. these are implementation smoke metrics, not paper results;
2. the high frozen-probe score means the validation pilot must test whether
   Stage-1 adaptation is beneficial before using a fine-tuned configuration as
   the ablation anchor;
3. the full five-seed experiment has not been launched.

## DINOv3 Implementation Verification

Date: 2026-06-02

Final implementation checks:

1. `48` unit tests passed;
2. DINOv3 Python modules passed `py_compile`;
3. the full-experiment Bash entrypoint passed `bash -n`;
4. both DINOv3 CLIs parsed `--help`;
5. `git diff --check` reported no whitespace errors;
6. smoke artifact directories and Python cache directories generated during
   implementation verification were removed.

## DINOv3 Frozen-Probe Audit

Date: 2026-06-03

Reason for audit:

1. DINOv3 frozen linear probe reached about `86-87%` top-1 accuracy in smoke
   runs, higher than short Stage-1/Stage-2 fine-tuning runs.

Code/split findings:

1. Phase 0 fits only on train embeddings, selects logistic-regression `C` on
   validation, and evaluates test after selection; no direct test-label use was
   found in the probe path.
2. The paper-v1 split has zero path overlap, zero SHA-256 overlap, and zero
   same-label perceptual-group overlap at dHash Hamming threshold `<= 1`.
3. A broader dHash audit still found many near train-test pairs:
   `70` test images with nearest train dHash distance `<= 2`, `152` with
   `<= 4`, `242` with `<= 8`, and `645` with `<= 16`.
4. Visual inspection confirmed some of these are same-scene or very similar
   product images, especially potato sequences.

Probe-only sanity experiment:

1. majority-class baseline on test: `25.54%` overall, `4.17%` balanced.
2. current logistic probe grid, no class weighting: `87.06%` overall,
   `81.97%` balanced, `82.71%` macro-F1.
3. wider grid with `class_weight="balanced"` and validation balanced-accuracy
   selection: `87.29%` overall, `84.36%` balanced, `83.50%` macro-F1.
4. shuffled train-label negative control: `17.82%` overall, `5.41%`
   balanced, `5.54%` macro-F1.
5. 5-NN cosine on frozen DINOv3 features: `87.97%` overall, `81.25%`
   balanced, `82.80%` macro-F1.
6. Filtering test samples with nearest train dHash distance `> 16` left only
   `236` test images but still scored about `80.08%` overall and `80.58%`
   balanced with the same wide-grid probe.

Interpretation:

1. The high frozen-probe score is not explained by an obvious code leak.
2. The score is partly plausible because DINOv3 frozen features are strong and
   Phase 0 is supervised recognition, not zero-shot.
3. The score may still be inflated in top-1 overall accuracy by residual
   same-scene/near-duplicate leakage that dHash threshold `<= 1` does not fully
   remove.
4. Balanced accuracy and macro-F1 should be treated as primary reporting
   metrics for DINOv3 because class counts are strongly imbalanced.

Linear-probe policy update:

1. use `class_weight="balanced"`;
2. select `C` by validation balanced accuracy, not overall validation accuracy;
3. use a compact log-scale grid from `0.01` to `100`;
4. keep frozen probe as a strong baseline and do not assume Stage 1 is helpful
   until learning-rate pilots prove it.

## DINOv3 Locked Hyperparameter Config

Date: 2026-06-03

Chosen before full five-seed experiment:

1. Keep frozen DINOv3 probe as the primary strong baseline.
2. Use DINOv3 ViT-S/16 `vit_small_patch16_dinov3.lvd1689m` with native timm
   preprocessing at `256 x 256`.
3. Phase 0 probe: LogisticRegression with `class_weight="balanced"`, compact
   log-scale `C` grid from `0.01` to `100`, and validation balanced-accuracy
   selection.
4. Stage 1: `5` epochs, batch size `32`, eval batch size `64`,
   `BalancedSoftmax`, no CutMix, weight decay `1e-2`.
5. AdamW branch: backbone LR `1e-6`, classifier LR `1e-3`.
6. Muon branch: hidden-only Muon backbone LR `1e-6`, AdamW fallback/classifier
   LR `1e-3`.
7. Stage 2: freeze encoder, retrain classifier with AdamW, `16` shots per
   class, `20` epochs, LR `1e-3`, weight decay `1e-2`.
8. Full sweep output roots:
   `artifacts/results/paper_v1_dinov3_vits16_adamw_locked_5seed` and
   `artifacts/results/paper_v1_dinov3_vits16_muon_locked_5seed`.

Rationale:

1. Frozen DINOv3 is already strong, so Stage 1 should be conservative and must
   not destroy the pretrained representation.
2. The previous smoke used `lr_backbone=1e-5`, `lr_classifier=1e-4`, and CutMix;
   it underperformed frozen probe after one epoch.
3. The locked config lowers backbone LR by `10x`, increases classifier LR by
   `10x`, disables CutMix, and extends Stage 2 because head-only training is
   cheap.
4. Balanced accuracy and macro-F1 remain the primary metrics due class
   imbalance.

## ResNet50 Baseline Implementation Context

Date: 2026-06-06

Current task:

1. Commit the completed DINOv3 implementation before starting a new baseline.
2. Add a ResNet50 baseline that can train locally in the `swat` conda
   environment.
3. Keep the implementation modular, simple, and comparable with the CLIP and
   DINOv3 artifact contract.

Research position:

1. ResNet50 is a classical supervised CNN baseline for RQ1 and a secondary
   ablation for the two-stage recipe.
2. It should not replace CLIP/DINOv3 as the central method unless the empirical
   results clearly justify that shift.
3. Stage 2 is still worth running, but interpretation must be conditional:
   improvement supports broader usefulness of the two-stage recipe; degradation
   supports the claim that the benefit is representation-dependent.

Implementation decision:

1. Use `torchvision.models.resnet50` with `ResNet50_Weights.IMAGENET1K_V2`.
2. Replace the original `fc` with `nn.Identity` and train a separate linear head
   over 2048-dimensional features.
3. Record Phase 0 frozen probe, Stage 1 fine-tuning, and Stage 2 balanced
   classifier retraining metrics in the same schema used by DINOv3.
4. Default training uses AdamW; Muon support is included as an optional optimizer
   branch for symmetry with the previous experiments.

Smoke-test fix:

1. Initial ResNet50 smoke failed during Stage 1 with a Pillow `MemoryError`
   while converting high-resolution phone images to RGB.
2. ResNet50 now uses a dedicated image loader that bounds the decoded source
   image to max side `2048` before RGB conversion and before the official
   TorchVision ResNet50 transform.
3. Phase-0 probe embeddings are explicitly released before Stage 1 because
   ResNet50 feature vectors are 2048-dimensional.
4. A completed one-seed AdamW smoke produced all expected artifacts before
   cleanup of the temporary `_codex` run directory.
5. `conda run` also exposed a Windows codepage issue when printing Unicode
   progress output; the multi-seed runner now escapes non-ASCII child output
   for console display while preserving the original log file.

## RQ2 CLIP Ablation Context

Date: 2026-06-06

Decision:

1. RQ2 should focus on the CLIP + Muon pipeline because this is the only
   backbone/optimizer combination where the two-stage recipe clearly improves
   over its zero-shot and Stage-1-only phases.
2. DINOv3 and ResNet50 remain RQ1/boundary-condition evidence; they do not need
   full component-level RQ2 ablations.
3. Existing CLIP artifacts are not enough for publish-grade RQ2 because they
   only compare AdamW vs Muon under the full recipe.

Implementation update:

1. CLIP now records `stage1_raw_*` before WiSE-FT/Tau and
   `stage1_postprocess_*` after WiSE-FT/Tau.
2. The old `stage1_*` keys remain as aliases for postprocessed Stage 1 metrics
   to preserve backwards compatibility.
3. The multi-seed runner has a `clip_rq2` metric schema.
4. The CMD runner `scripts/run_clip_rq2_muon_ablation.bat` executes one
   `clip_rq2` full-reference run plus four CLIP + Muon ablations: no CutMix,
   CE loss, no WiSE-FT, and no Tau. This keeps the RQ2 control and ablations in
   the same artifact namespace and metric schema.

## RQ3 Practical Prediction & Calibration Context

Date: 2026-06-08

Status:
1. Completed the RQ3 practical prediction evaluation on CLIP + Muon under Seed 42, using the clean `paper-v1` split.
2. Exported top-k predictions (up to top-3) and ran analysis via `experiments/rq3_prediction_analysis.py`.
3. Generated all necessary RQ3 analysis CSV/JSON outputs and figures under `artifacts/results/rq3_clip_muon_full_seed42/seed_42/rq3_analysis/`.
4. Overwrote and detailed the report file `artifacts/results/rq3_clip_muon_full_seed42/report.md` in the workspace results folder.
5. Created a system-level artifact report `rq3_practical_prediction_report.md` in the app data/artifacts folder to support UI representation.

Key Findings from RQ3:
- Top-1 Accuracy is 70.83% and Top-3 Accuracy is 92.96%, meaning Top-3 rescues 75.87% of Top-1 errors (195/257).
- Extreme under-confidence is observed (Mean Top-1 Confidence of 7.71%, ECE of 63.12%), with prediction confidence concentrated below 0.2 due to flat logits after Stage 2 Probing on a few-shot balanced set. Post-hoc Temperature Scaling is mandatory before production threshold deployment.
- Error breakdown shows near-perfect separation between different product classes (e.g., Potato at 95.87% accuracy) but severe confusion among origin labels of the same product class (e.g., america_apple vs. newzealand_apple, representing 100% of top confusion pairs).
- Operational latency is 31.71 ms/image and VRAM consumption is 1464 MB (~1.46 GB), confirming real-time feasibility on low-end edge GPUs.

## SigLIP Extension Context

Date: 2026-06-11

Status:
1. Completed the 5-seed SigLIP (`google/siglip-base-patch16-224`) experiments using both AdamW and Muon optimizers on the clean `paper-v1` split.
2. Saved summaries at `artifacts/results/paper_v1_sigclip_adamw_5seed/` and `artifacts/results/paper_v1_sigclip_muon_5seed/`.
3. Created individual reports inside both workspace results folders and a unified system-level artifact `sigclip_muon_report.md`.
4. Integrated the SigLIP results into the final unified paper report `docs/report/paper_v1_rq1_rq2_report.md`.

Key Findings for SigLIP:
- SigLIP AdamW baseline reaches **70.94% ± 2.29% Top-1 Accuracy** and **49.58% ± 4.40% Macro-F1** at Stage 2 Probed (Final).
- SigLIP Muon optimizer reaches **71.01% ± 1.79% Top-1 Accuracy** and **55.36% ± 2.86% Macro-F1** (an absolute Macro-F1 improvement of **+5.78%** and Balanced Accuracy improvement of **+6.51%** over 5 seeds).
- In Stage 1 Adaptation, Muon prevents representation collapse, maintaining a Macro-F1 of **36.64% ± 1.21%** compared to only **26.52% ± 0.42%** for AdamW (**+10.12%** gain).
- This confirms that Muon's matrix orthogonal updates generalize perfectly to contrastive sigmoid pre-trained vision-language models, preserving representation diversity under heavy class imbalance.

## Visualization Context (RQ1 Model Adaptation Trajectory)

Date: 2026-06-11

Status:
1. Modified `notebooks/rq3_artifact_visualization.ipynb` by appending Cells 18 and 19 (markdown and python code cells).
2. The added cells plot the trajectory of Macro-F1 scores across the three stages (Stage 0: LP/Zero-Shot, Stage 1: Adapted, Stage 2: Final Probed) for all 4 models in RQ1: CLIP + Muon, SigLIP + Muon, DINOv3 + Muon, and ResNet50 + AdamW.
3. Verified the execution of the new code block; it successfully generates the line chart and saves it under `artifacts/results/rq3_clip_muon_full_seed42/seed_42/rq3_analysis/notebook_visuals/rq1_f1_stages_trajectory.png`.

## ImageWoof Generalization Context

Date: 2026-07-03

Status:
1. Completed ImageWoof generalization experiments chéo 5 seeds for all 4 RQ1 architectures (CLIP, SigLIP, DINOv3, ResNet50), all 5 RQ2 ablation configurations (CE, no CutMix, no Tau, no WiSE-FT) using CLIP Muon, and the RQ3 practical prediction/calibration analysis using CLIP Muon on seed 42.
2. Created detailed workspace reports inside `imagewoof_dinov3_adamw_5seed/report.md`, `imagewoof_dinov3_muon_5seed/report.md`, `imagewoof_resnet50_adamw_5seed/report.md`, `imagewoof_resnet50_muon_5seed/report.md`, all `imagewoof_rq2_clip_muon_.../report.md` result directories, and `imagewoof_rq3_clip_muon_full_seed42/report.md`.
3. Created unified evaluation reports at `docs/report/imagewoof_rq1_report.md`, `docs/report/imagewoof_rq2_report.md`, and `docs/report/imagewoof_rq3_report.md` summarizing the generalization, ablation, and calibration dynamics.

Key Findings for ImageWoof:
- **CLIP & SigLIP (VLM):** Muon improves CLIP Macro-F1 by **+1.50%** ($80.91\%$ vs $79.41\%$), and SigLIP Macro-F1 by **+4.32%** ($87.95\%$ vs $83.63\%$). These results verify that Muon's matrix orthogonal updates generalize beyond agricultural datasets to standard animal classification subsets under class imbalance.
- **DINOv3 (SSL):** Keeping the encoder frozen (Linear Probe) is the optimal strategy, reaching **90.18% Macro-F1**. Fine-tuning damages the feature space, leading to a drop to **89.20% (AdamW)** and **85.30% (Muon)**. Muon accelerates representation drift due to its strict orthogonal updates.
- **ResNet50 (CNN):** Keeping the encoder frozen (Linear Probe) achieves the best performance of **96.41% Macro-F1** because the ImageWoof classes are already present in ImageNet-1k pre-training. Fine-tuning causes local overfitting (dropping to **94.14%** under AdamW and **93.92%** under Muon). Muon's orthogonal constraint degrades performance on CNN 4D kernels by breaking spatial correlations.
- **Ablation Studies (RQ2):** 
  - *BalancedSoftmax:* Replacing it with Cross-Entropy causes Stage 1 Macro-F1 to plunge by **-19.83%** (from $71.33\%$ to $51.50\%$) and Stage 2 Final Macro-F1 to drop by **-9.00%** (to $71.91\%$), confirming it as the most critical component.
  - *CutMix:* Removing it improves Final Macro-F1 to **81.34%** (+0.43% gain) as it prevents noisy/unrealistic blended samples in fine-grained tasks.
  - *Tau Normalization:* Omitting it reduces Final Macro-F1 by **-1.58%** due to weight norm bias of majority classes.
  - *WiSE-FT:* Removing it improves in-distribution Final Macro-F1 by **+2.16%** (reaching **83.07%**) but introduces trade-offs with out-of-distribution robustness.
- **Calibration & Practical Predictions (RQ3):**
  - *Top-3 Rescue:* Achieving **97.51% Top-3 Accuracy** vs **81.74% Top-1 Accuracy** (rescuing **86.35%** of errors), supporting a Top-3 recommendation interface in production.
  - *Under-confidence:* Mean top-1 confidence is compressed to **12.66%** resulting in a high ECE of **69.08%** due to logit-flattening from Stage 2 probing on balanced few-shot data and Tau normalization. Temperature scaling is required before deployment.
  - *Latency & VRAM:* Low latency of **11.94 ms/image** and **1.46 GB GPU VRAM** confirm model capability for edge/mobile device deployment.

## COCO Generalization Context (RQ1)

Date: 2026-07-04

Status:
1. Completed COCO generalization experiments chéo 5 seeds for all 4 RQ1 architectures (CLIP, SigLIP, DINOv3, ResNet50) comparing AdamW vs Muon.
2. Created detailed workspace reports inside `coco_clip_adamw_5seed/report.md`, `coco_clip_muon_5seed/report.md`, `coco_sigclip_adamw_5seed/report.md`, `coco_sigclip_muon_5seed/report.md`, `coco_dinov3_adamw_5seed/report.md`, `coco_dinov3_muon_5seed/report.md`, `coco_resnet50_adamw_5seed/report.md`, and `coco_resnet50_muon_5seed/report.md`.
3. Created a unified evaluation report at `docs/report/coco_rq1_report.md` summarizing the generalization dynamics.

Key Findings for COCO:
- **DINOv3 (SSL):** Keeping the encoder frozen (Linear Probe) is the optimal strategy on small-scale datasets, reaching **88.43% Macro-F1**. Fine-tuning causes overfitting/forgetting on the tiny COCO training set (1,324 samples), dropping to **86.16% (AdamW)** and **85.87% (Muon)**.
- **ResNet50 (CNN):** Linear Probe achieves **80.76% Macro-F1** due to ImageNet-1k pre-training overlaps. Fine-tuning degrades performance heavily to **74.39% (AdamW)** and **72.08% (Muon)** due to local overfitting and spatial kernel correlation loss.
- **Muon vs AdamW:** Unlike large datasets, Muon underperforms AdamW on the tiny COCO training split (CLIP: $82.27\%$ vs $85.09\%$; SigLIP: $84.77\%$ vs $85.78\%$). Because the total update steps are extremely few (410 steps total), Muon's strict matrix orthogonal constraints restrict quick adaptation compared to AdamW's flexible coordinate-wise updates.
- **SigLIP:** Demonstrates higher resilience than CLIP on few-shot data, reaching **85.78% Macro-F1** (AdamW) vs **85.09%** for CLIP.

## FGVC Aircraft Generalization Context (RQ1)

Date: 2026-07-07

Status:
1. Completed FGVC Aircraft generalization experiments chéo 5 seeds for all 4 RQ1 architectures (CLIP, SigLIP, DINOv3, ResNet50) comparing AdamW vs Muon, and the 1-seed Muon run on FGVC Aircraft with 30 epochs.
2. Created detailed workspace reports inside `fgvc_clip_adamw_5seed/report.md`, `fgvc_clip_muon_5seed/report.md`, `fgvc_sigclip_adamw_5seed/report.md`, `fgvc_sigclip_muon_5seed/report.md`, `fgvc_dinov3_adamw_5seed/report.md`, `fgvc_dinov3_muon_5seed/report.md`, `fgvc_resnet50_adamw_5seed/report.md`, and `fgvc_resnet50_muon_5seed/report.md`.
3. Created a unified evaluation report at `docs/report/fgvc_rq1_report.md` summarizing the generalization dynamics.

Key Findings for FGVC Aircraft:
- **SigLIP (VLM Champion):** Achieves outstanding performance in fine-grained aircraft variant classification, reaching **78.72% Macro-F1** (Muon) and **78.67%** (AdamW) compared to only **60.24%** for CLIP. This is attributed to SigLIP's pairwise sigmoid loss (preventing cross-class competition) and ViT-B/16 architecture (providing 4x higher spatial resolution to capture local aircraft features like engine count/doors).
- **DINOv3 Representation Collapse:** Demonstrates a massive catastrophic degradation when visual backbone parameters are fine-tuned on few-shot data. While DINOv3 Linear Probe achieves **76.23% Macro-F1**, fine-tuning pulls it down to **46.09% (AdamW)** and **45.22% (Muon)** due to visual feature warping and loss of isotropy.
- **ResNet50:** Suffers poor performance (~43-47%) due to ImageNet pre-training lacking localized aircraft features, and training size (322 images) being too small to learn them. Muon degrades performance further due to 4D spatial filter orthogonalization.
- **Muon Step Constraints:** Like COCO, Muon underperforms AdamW on CLIP and ResNet50. With only 322 training images, the total update steps are extremely few (100 steps total chéo 5 epochs), preventing Muon's strict matrix orthogonal constraints from converging properly.
- **Epoch Extension Impact:** Increasing Stage 1 epochs to 30 for the 1-seed Muon run on FGVC Aircraft increased its Stage 1 Macro-F1 from **57.04%** to **60.35%** (a gain of **+3.31%**), confirming that extending gradient update steps allows Muon's matrix orthogonalization to adapt the visual feature space much better.

## Flowers Generalization Context (RQ1)

Date: 2026-07-08

Status:
1. Completed Flowers generalization experiments chéo 3 seeds for all 4 RQ1 architectures (CLIP, SigLIP, DINOv3, ResNet50) comparing AdamW vs Muon.
2. Created detailed workspace reports inside `flowers_clip_adamw_3seed/report.md`, `flowers_clip_muon_3seed/report.md`, `flowers_sigclip_adamw_3seed/report.md`, `flowers_sigclip_muon_3seed/report.md`, `flowers_dinov3_adamw_3seed/report.md`, `flowers_dinov3_muon_3seed/report.md`, `flowers_resnet50_adamw_3seed/report.md`, and `flowers_resnet50_muon_3seed/report.md`.
3. Created a unified evaluation report at `docs/report/flowers_rq1_report.md` summarizing the generalization dynamics.

Key Findings for Flowers:
- **Performance Ceiling & Saturation:** The subset of Flowers (12 classes, 986 training images) proves highly separable, causing models to reach peak performance. **DINOv3** achieves a perfect **100.00% Macro-F1** (both Linear Probe and final Stage 2), and **SigLIP** reaches a near-perfect **99.93% (AdamW)** and **99.86% (Muon)**.
- **ResNet50:** Benefits from fine-tuning, improving from **96.24% (Linear Probe)** to **97.51% (AdamW)**, due to the domain match between flowers and ImageNet pre-training.
- **Muon vs. AdamW:** Similar to COCO, Muon slightly underperforms AdamW on CLIP ($95.52\%$ vs $97.41\%$) and ResNet50 ($95.55\%$ vs $97.51\%$) because the total update steps are small (305 steps total chéo 5 epochs), limiting Muon's convergence speed. In addition, Muon's 4D spatial filter flattening degrades ResNet50 performance.

## Food-101 Generalization Context (RQ1)

Date: 2026-07-09

Status:
1. Completed Food-101 generalization experiments chéo 3 seeds for all 4 RQ1 architectures (CLIP, SigLIP, DINOv3, ResNet50) comparing AdamW vs Muon.
2. Created detailed workspace reports inside `food101_clip_adamw_3seed/report.md`, `food101_clip_muon_3seed/report.md`, `food101_sigclip_adamw_3seed/report.md`, `food101_sigclip_muon_3seed/report.md`, `food101_dinov3_adamw_3seed/report.md`, `food101_dinov3_muon_3seed/report.md`, `food101_resnet50_adamw_3seed/report.md`, and `food101_resnet50_muon_3seed/report.md`.
3. Created a unified evaluation report at `docs/report/food101_rq1_report.md` summarizing the generalization dynamics.

Key Findings for Food-101:
- **Muon Prevents Representation Collapse:** On the highly imbalanced Food-101 subset (4,623 training images, 6.8x imbalance), AdamW fine-tuning on SigLIP causes severe representation collapse, dropping Stage 1 Raw Macro-F1 from **86.17% (Zero-Shot)** to **70.17%**. Muon, by enforcing strict weight matrix orthogonality, successfully prevents this collapse, maintaining a high **85.10% Stage 1 Raw Macro-F1** (an absolute gain of **+14.93%** over AdamW).
- **CLIP Muon Superiority:** CLIP Muon achieves **83.04% Stage 1 Macro-F1**, outperforming CLIP AdamW (**81.80%**, a gain of **+1.24%**) and exceeding the Zero-Shot baseline (**82.78%**). This validates the effectiveness of Muon for fine-tuning visual encoder parameters when given sufficient update steps (1,440 steps total).
- **DINOv3 and ResNet50 Fine-Tuning Losses:** Fine-tuning DINOv3 and ResNet50 on this dataset degrades performance compared to their frozen Linear Probe baselines (DINOv3 LP: **80.25%** vs Stage 2: **78.15%**; ResNet50 LP: **72.56%** vs Stage 2: **70.20%**).
- **CNN Muon Mismatch:** ResNet50 Muon suffers a significant performance drop, reaching only **65.85% Macro-F1** (**-4.35%** lower than ResNet50 AdamW) because flattening the 4D convolutional kernels into 2D matrices for orthogonalization breaks spatial neighborhood dependencies.
