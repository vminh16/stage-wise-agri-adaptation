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
