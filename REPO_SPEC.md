# SWAT Repository Context Spec

Last verified: 2026-05-27 from local repository files.

## Purpose

This repository implements **SWAT: Few-Shot Recognition via Stage-Wise Retrieval-Augmented Finetuning**. The project adapts pretrained vision-language models, mainly CLIP/OpenCLIP variants, for few-shot image recognition by combining downstream few-shot examples with pretraining images retrieved from LAION-style data.

The README states the core problem as few-shot recognition with retrieved pretraining images, and frames SWAT as addressing two retrieved-data issues: domain gap and imbalanced distribution. The training scripts confirm the main SWAT recipe: stage 1 uses `--method cutmix` with `--data_source fewshot+retrieved`; later stages retrain on few-shot data.

## Verified Evidence Sources

The repository summary in this spec is cross-checked against these local sources:

- `README.md`: project goal, paper context, usage commands, baseline commands.
- `DATASETS.md`: expected dataset/retrieved-data layout, fixed splits, few-shot split generation.
- `retrieval/RETRIEVAL.md`: LAION retrieval workflow, safety warning, sampling strategy, expected `T2T500.txt` output.
- `utils/parser.py`: CLI arguments, data-source routing, config loading, method side effects.
- `main.py`: stage-wise execution flow, WiSE-FT, tau normalization, final result summary.
- `utils/dataloader.py`, `utils/datasets/dataset_utils.py`: split file format and dataloader behavior.
- `utils/models.py`, `utils/optimizers.py`, `utils/losses.py`, `utils/training.py`: model loading, classifier setup, trainable parameters, losses, training loops.
- `retrieval/*.py`: string matching, image download, feature extraction, and sampling implementation.
- `scripts/*.sh`: reproducible command wrappers for SWAT and baselines.

## High-Level Architecture

- `main.py` is the primary experiment entrypoint. It parses args, creates loggers, seeds training, loads the VLM, builds text prompts, creates a classifier head, runs stage 1 training, optionally runs stage 2 linear probing and stage 2 few-shot finetuning, then prints a CSV-like result row.
- `utils/` contains the reusable training stack:
  - `parser.py`: command-line args and dataset split routing.
  - `logger.py`: output directory, checkpoint directory, logs, `loss.csv`, and device selection.
  - `extras.py`: image transforms, CLIP/OpenCLIP engine loading, helper metrics.
  - `prompt.py`: prompt/template construction and cached prompt embeddings.
  - `models.py`: model/classifier setup and checkpoint/test-score saving.
  - `dataloader.py`: dataset construction, pre-extracted feature flow, mixed few-shot/retrieved loaders, unlabeled loaders.
  - `training.py`: zeroshot, probing, CMLP, finetuning, mixup, CutMix, CMO, FixMatch, FLYP, and related loops.
  - `losses.py`: CE, weighted CE, focal loss, balanced softmax.
  - `datasets/`: split-file-backed datasets plus ImageNet/iNat helpers.
- `retrieval/` contains the LAION retrieval pipeline: synonym/query preparation, SQLite FTS string matching, URL/image download, metadata/caption mapping, feature extraction, and class-balanced sampling.
- `scripts/` contains bash wrappers for paper-style experiments: SWAT, SWAT+, finetuning, probing, REAL-Prompt, REAL-Linear, CMLP, zero-shot, and batch runs.
- `data/` stores metadata and split files, not the full images. Each dataset directory contains train/val/test, few-shot splits, retrieval splits, and metrics JSON files used for prompts/retrieval.
- `plots_tables/` contains scripts to reproduce paper figures/tables from saved results/logs.
- `backup_scripts/` contains shell helpers for zipping/uploading retrieved images.

## Runtime Configuration

`config.yml` defines two absolute roots:

```yaml
dataset_path: /scratch/group/real-fs/dataset/
retrieved_path: /scratch/group/real-fs/retrieved/
```

These paths are consumed by `utils/parser.py` and retrieval scripts. On a different machine, update `config.yml` before running experiments.

The environment instructions target Linux conda with Python 3.8, PyTorch/torchvision, OpenCLIP, OpenAI CLIP, img2dataset, pandas, tensorboard, timm, and related packages. The checked-in `requirements.txt` is a conda explicit-style environment file for `linux-64`.

## Data Model

Split files use three whitespace-separated fields:

```text
image_path class_id source_flag
```

- `source_flag = 1`: downstream/few-shot image.
- `source_flag = 0`: retrieved image.

For downstream data, `image_path` is usually relative to `dataset_path/<dataset>`. For retrieved data, `T2T500.txt` entries may be absolute paths under `retrieved_path/<dataset>`.

`utils.datasets.dataset_utils.MyDataset` loads one or more split files plus one or more root paths, prepends the root path to each split line, opens images with torchvision's default loader, applies the selected transform, and returns `(image, label, sampled_tokenized_prompt, source_flag)`.

## Main Training Workflow

1. `parse_args()` reads CLI options and `config.yml`.
2. `set_logger()` creates `output/<folder>/output_<dataset>/<case_name>/`, `model_ckpts/`, `loss.csv`, and logger handlers.
3. `set_training_seed()` seeds Python, NumPy, and PyTorch and sets deterministic cuDNN behavior.
4. `set_model()` calls `get_engine()` to load CLIP/OpenCLIP and the matching tokenizer/preprocess.
5. `set_prompt()` loads or creates prompt text, tokenized prompts, and prompt tensors from `data/<dataset>/<dataset>_metrics-LAION400M.json`.
6. `set_classifier()` initializes `MyLinear`, usually from averaged text embeddings for `REAL-Prompt`, `REAL-Linear`, or `text`.
7. `run_stage1_finetuning()` builds dataloaders, loss, optimizer, scheduler, optional zero-shot check, then dispatches by `args.method`.
8. Stage 1 optionally evaluates WiSE-FT interpolation and tau-normalized classifier weights, saves scores/confusion matrices/checkpoints, and returns the best checkpoint path.
9. Unless `--skip_stage2` is set, `run_stage2_probing()` reloads the stage 1 checkpoint, extracts features, and trains a linear probe on few-shot data.
10. Unless `--skip_stage2` is set, `run_stage2_FSFT()` reloads the stage 1 checkpoint and runs 10 epochs of few-shot finetuning.
11. The process prints a CSV-like result summary:
    `dataset,method,data_source,cls_init,shots,seed,retrieval_split,stage1_acc,wsft_acc,stage2_lp_acc,stage2_fsft_acc`.

## Key Methods

- `zeroshot`: no training; checks zero-shot classifier accuracy and skips stage 2.
- `probing` / `REAL-Linear` / `CMLP`: freeze visual encoder and train classifier/text-adaptation components.
- `finetune`: train visual encoder plus classifier head with CE-style loss.
- `cutmix`: SWAT's stage 1 default in `scripts/run_dataset_seed_SWAT.sh`; combines few-shot and retrieved data through the unified training split and applies CutMix.
- `cutmix-fs`, `mixup-fs`, `finetune-mixed`: use an additional few-shot dataloader alongside mixed/retrieved data.
- `fixmatch`: uses labeled and unlabeled loaders.
- `FLYP`: contrastive fine-tuning with image/text pairs, with optional text-tower locking.

## Retrieval Workflow

The retrieval docs and scripts implement this path:

1. Build or reuse class synonyms/alternate names in dataset metric JSON files.
2. Use `laion_parser.py` with SQLite FTS tables to find LAION captions matching class names/synonyms.
3. Use `laion_downloader.py` and img2dataset to download matched URLs and restructure images by class.
4. Use `process_meta_map.py` to map downloaded images to captions.
5. Use `extract_mined_feature.py` to extract image and caption features into `<dataset>_<model_cfg>_mined.pth`.
6. Use `sample_retrieval.py` to sample class-balanced retrieval splits such as `T2T500.txt`.

The default documented sampling method is prompt-to-caption ranking (`T2T-rank`) with 500 samples per class, producing split files copied into `data/<dataset>/`.

## Two Main Execution Paths

### Path A: Train With Existing Splits

Use when `data/<dataset>/*.txt`, prompt metric JSON, downstream images, and retrieved images already exist.

Typical command:

```bash
bash scripts/run_dataset_seed_SWAT.sh semi-aves 1
```

Practical viability: highest for reproducing experiments because it follows the checked-in scripts and avoids rebuilding LAION retrieval artifacts.

Approximate compute shape: stage training loops are `O(E * Batches * model_forward_backward)` time and `O(batch_size * activation_size + model_size)` memory, with extra checkpoint/log artifacts under `output/` and `results/`.

### Path B: Rebuild Retrieval Splits

Use when retrieved split files or retrieved image folders are missing.

Typical flow:

```bash
cd retrieval
python laion_parser.py --dataset semi-aves
python laion_downloader.py --dataset semi-aves --sampling all
python process_meta_map.py semi-aves
python extract_mined_feature.py --dataset semi-aves --model_cfg vitb32_openclip_laion400m
python sample_retrieval.py --prefix T2T500 --num_samples 500 --sampling_method T2T-rank --dataset semi-aves
```

Practical viability: lower than Path A because it depends on large LAION database files, URL availability, storage, network throughput, GPU feature extraction, and safety review of downloaded content.

Approximate compute shape: string matching scales with the number of classes, synonym terms, and FTS shards; feature extraction scales as `O(num_retrieved_images * model_forward)` time and stores feature tensors plus image/caption metadata.

## Outputs and Ignored Artifacts

Training creates:

- `output/<experiment>/output_<dataset>/<case_name>/main.log`
- `output/<experiment>/output_<dataset>/<case_name>/loss.csv`
- `output/<experiment>/output_<dataset>/<case_name>/stage*_model_best-epoch_*_best.pth`
- `output/<experiment>/output_<dataset>/<case_name>/stage*_test_scores.json`
- `output/<experiment>/output_<dataset>/<case_name>/stage*_test_confusion_matrix.pkl`
- `results/<experiment>/<dataset>.csv`

The `.gitignore` excludes generated outputs, model checkpoints, `.pth`, `.pkl`, `.csv`, plots, downloaded databases, parquet files, `pre_extracted/`, and prompt caches. The checked-in `clean_up.py` deletes `pre_extracted` and `prompts` directories inside `data/`.

## Known Risks and Caveats

- `config.yml` currently points to Linux scratch paths; experiments will fail on machines without matching dataset/retrieved roots.
- Retrieval docs warn that LAION-derived retrieved images may contain unsafe or NSFW content; inspect and handle downloaded data carefully.
- Full retrieval requires a very large LAION SQLite database and substantial storage; `retrieval/RETRIEVAL.md` mentions a pre-created `laion400m.db` file of 135 GB.
- The conda environment file is `linux-64`; Windows execution may need WSL/Linux, a separate environment, or dependency adjustment.
- `utils/extras.py` references `InterpolationMode.BICUBIC` in the validation branch of `transform()`, but this symbol is not imported in that file. The current main validation path normally uses model preprocess transforms from CLIP/OpenCLIP, but direct calls to `transform(..., mode!='train')` should be checked before use.
- `utils/logger.py` attaches handlers to the root logger and does not clear existing handlers. Multiple `main.py` runs in the same Python process may duplicate log lines.
- Some code paths are present but not fully wired in `utils/parser.py`; for example parser choices include `ltrain`, `ltrain+val`, and unlabeled combinations, but the final split-routing block only implements `fewshot`, `retrieved`, `fewshot+retrieved`, and `dataset-cls`.

## Safe Editing Guidelines for Future Work

- Preserve split-file format: `path label source_flag`.
- Update `config.yml` rather than hardcoding local dataset paths into code.
- Treat `output/`, `results/`, `data/*/pre_extracted/`, and `data/*/prompts/` as generated artifacts.
- Prefer adding focused scripts or flags around existing `main.py`/`utils` abstractions instead of duplicating training loops.
- Before changing a method, trace `utils/parser.py -> main.py -> utils/dataloader.py -> utils/training.py`, because several args are mutated during parsing and stage transitions.
- Avoid committing generated `.pth`, `.pkl`, `.csv`, downloaded LAION metadata, prompt caches, and pre-extracted features.

## Current User Research Context: Agricultural Recognition

Updated on 2026-05-27 after scanning `data/tlu-states`.

The active research direction is no longer to reproduce SWAT's LAION retrieval pipeline. The project should adapt SWAT's stage-wise foundation-model training idea to an agricultural product recognition study.

User requirements:

- Use CLIP or DINOv3.
- Use AdamW or Muon.
- Replace retrieval with recognition.
- Answer three research questions: model comparison, ablation study, and practical prediction.

Local dataset context:

- New dataset root: `data/tlu-states`.
- Observed image-like files: 6,325.
- Observed XML annotations: 5,410.
- Raw folder labels are origin/product pairs such as `america_apple`, `china-potato`, and `dalat-strawberry`.
- Product-level labels can be derived as five classes: `apple`, `grape`, `orange`, `potato`, `strawberry`.
- XML annotations use object name `fruit` in sampled files, so they are useful for localization/crop ablations rather than product labels.

Recommended research framing:

- Primary task: product recognition.
- Secondary task: origin-product pair recognition.
- Main track: CLIP-first baseline, DINOv3 recognition backbone, then hybrid late fusion.
- Correct SWAT framing: SWAT motivates stage-wise adaptation, but this project removes external retrieval and studies recognition-centered adaptation on the agricultural dataset.

Detailed research spec:

- `docs/superpowers/specs/2026-05-27-agri-recognition-research-design.md`

Implementation plan:

- `docs/superpowers/plans/2026-05-27-agri-recognition-implementation-plan.md`
