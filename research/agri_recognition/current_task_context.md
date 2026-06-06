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
