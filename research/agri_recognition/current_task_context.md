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
