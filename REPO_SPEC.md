# REPO SPEC - Agri Recognition From SWAT

Updated: 2026-05-27

## 1. Current Project Context

This repository started from the SWAT codebase:

> Few-Shot Recognition via Stage-Wise Retrieval-Augmented Finetuning.

The current research project is no longer the original LAION retrieval task. The
project has been redirected to agricultural product recognition on the local
dataset:

```text
data/tlu-states
```

The research requirement from the instructor is interpreted as:

1. use CLIP/OpenCLIP first, then evaluate DINOv3 and a CLIP-DINO hybrid;
2. use AdamW first, with Muon left as an optional optimizer comparison;
3. replace retrieval with recognition;
4. answer three research questions: model comparison, ablation study, and
   practical prediction.

## 2. Final Stage 1 Task Definition

The Stage 1 task is folder-level image classification.

Each folder under:

```text
data/tlu-states/images
```

is one independent class. The main classifier therefore predicts 30 classes.

Product-level groupings such as `apple`, `grape`, `orange`, `potato`, and
`strawberry` are not the main labels. They are retained as metadata for error
analysis and ablation.

## 3. Dataset Snapshot From EDA

EDA artifacts are stored in:

```text
research/agri_recognition/eda/outputs
```

Current verified counts:

- folder-level classes: 30
- image files: 6,325
- XML annotation files: 5,410
- total files under dataset root: 14,447
- product groups: 5

Product image counts:

| Product | Images |
| --- | ---: |
| potato | 2,322 |
| apple | 1,874 |
| grape | 1,231 |
| orange | 580 |
| strawberry | 318 |

Important dataset risks:

- Class imbalance is large. The smallest folder has 43 images and the largest
  folder has 1,501 images.
- There are naming variants such as `china_*` versus `chinese_*`, and
  `vietnam_*` versus `vietnamese_*`. Stage 1 keeps them as separate labels, but
  this must be discussed in analysis.
- Existing `train_pairs.txt`, `val_pairs.txt`, and `test_pairs.txt` only cover
  five potato/strawberry pairs and are not suitable as the final 30-class split.
- XML annotations are incomplete across folders. They are useful for later crop
  or localization ablations, not for Stage 1 labels.
- There are `.heic` images, so the image loading pipeline should include HEIC
  support or filter/convert those files explicitly.

## 4. Repository Layout After Cleanup

```text
.
|-- README.md
|-- REPO_SPEC.md
|-- LICENSE
|-- requirements.txt
|-- config.yml
|-- main.py
|-- testing.py
|-- utils/
|-- research/agri_recognition/
|-- docs/superpowers/
|-- tests/
`-- data/tlu-states/        # ignored by git
```

## 5. Code Kept For Reuse

The following files are kept because they contain reusable patterns even though
they are not yet the clean Stage 1 training pipeline.

| Path | Keep Reason | Current Risk |
| --- | --- | --- |
| `main.py` | Stage-wise training orchestration, WiSE-FT, tau normalization ideas | tightly coupled to SWAT datasets, few-shot files, and retrieval flags |
| `testing.py` | validation, confusion matrix, per-class score calculation | imports ImageNet OOD and old dataset registry |
| `utils/models.py` | CLIP/OpenCLIP model loading, linear classifier head, checkpoint helpers | assumes fixed CLIP feature dimensions and old dataset class counts |
| `utils/optimizers.py` | AdamW setup, warmup cosine scheduler, parameter grouping | no Muon support yet; CLIP-specific `model.visual` assumptions |
| `utils/losses.py` | CE, Focal, WeightedCE, BalancedSoftmax | some losses reference Semi-Aves hard-class logic |
| `utils/logger.py` | experiment output folder and logging pattern | output naming still SWAT-style |
| `utils/extras.py` | transforms, CLIP/OpenCLIP engine loader, utility functions | imports both `open_clip` and `clip`; contains Semi-Aves-specific analysis helpers |
| `utils/randaugment.py` | augmentation operators for later ablation | not needed for the first zero-shot baseline |
| `utils/features.py` | text/image feature extraction helpers | has duplicated function names and CLIP-specific assumptions |
| `utils/dataloader.py` | examples of split-file loaders and pre-extracted feature loaders | current split format is not yet TLU folder-class format |
| `utils/training.py` | reference training loops for probing, finetuning, CutMix, MixUp | large monolithic file; should be mined, not used directly |
| `utils/datasets/` | old dataset wrapper examples | current TLU dataset needs a new dataset wrapper |

## 6. Code Removed

The following old SWAT components were removed after path verification because
they are not part of the recognition-focused project:

- `retrieval/`
- `plots_tables/`
- `backup_scripts/`
- `scripts/`
- `assets/`
- `prepare_datasets_labels.py`
- `prepare_fewshot_txt.py`
- `clean_up.py`
- `DATASETS.md`
- `ENV.md`
- generated `__pycache__/` folders

These can be recovered from the initial git commit if needed.

## 7. Environment State

The intended environment is named `swat`.

Observed state on 2026-05-28:

- Conda lists `C:\Users\USER\anaconda3\envs\swat`.
- `conda run -n swat python` resolves to
  `C:\Users\USER\anaconda3\envs\swat\python.exe`.
- PyTorch 2.7.1+cu118 and torchvision 0.22.1+cu118 are installed.
- CUDA is available in the `swat` environment.
- OpenAI CLIP, OpenCLIP, pillow-heif, NumPy, scikit-learn, and Pillow are
  installed.

Use this environment for all baseline and training commands:

```powershell
conda run -n swat python -m unittest discover -v
conda run -n swat python experiments/clip_baseline_2stage.py --help
```

## 8. Current Research Direction

Stage 1 should implement the following pipeline:

1. Build a manifest from `data/tlu-states/images`, with columns:
   `path`, `label`, `class_id`, `origin`, `product`, `extension`.
2. Generate stratified train/val/test splits over the 30 folder labels.
3. Run CLIP/OpenCLIP zero-shot recognition using prompts derived from folder
   labels.
4. Run CLIP/OpenCLIP linear probing or classifier-head training.
5. Fine-tune visual encoder with AdamW after the baseline is stable.
6. Report top-1 accuracy, macro-F1, balanced accuracy, per-class recall, and
   confusion matrix.
7. Use product and origin metadata for secondary analysis.

## 9. Next Implementation Boundary

The next code should not start from old `main.py` directly. A cleaner path is:

```text
research/agri_recognition/
|-- datasets/
|-- experiments/
|-- models/
|-- training/
`-- evaluation/
```

The old SWAT code should be used as reference only. This avoids importing
retrieval assumptions into the agricultural recognition paper.
