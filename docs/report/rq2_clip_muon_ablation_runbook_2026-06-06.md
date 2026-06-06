# RQ2 CLIP Muon Ablation Runbook

Date: 2026-06-06

## Objective

RQ2 tests which components of the CLIP-based two-stage recognition pipeline
contribute to agricultural product recognition performance. The controlled
reference is the existing CLIP + Muon full recipe:

- CLIP ViT-B/32
- Muon visual fine-tuning
- BalancedSoftmax
- CutMix enabled
- WiSE-FT enabled
- Tau normalization enabled
- Stage 2 balanced 16-shot classifier retraining

## New Metrics

The CLIP experiment now records:

- `stage1_raw_*`: best Stage 1 model before WiSE-FT/Tau.
- `stage1_postprocess_*`: Stage 1 after WiSE-FT/Tau.
- `stage1_*`: retained as a backward-compatible alias for postprocess metrics.
- final `overall_accuracy`, `balanced_accuracy`, and `macro_f1`: Stage 2 output.

Additional confusion matrices:

- `stage1_raw_confusion_matrix.csv`
- `stage1_postprocess_confusion_matrix.csv`
- `confusion_matrix.csv`

## RQ2 Runs

The full CMD runner executes one CLIP + Muon reference run and four ablations.
The reference is necessary because it uses the same `clip_rq2` metric schema,
manifest format, and output namespace as the ablations:

1. `rq2_clip_muon_full_5seed`
2. `rq2_clip_muon_no_cutmix_5seed`
3. `rq2_clip_muon_ce_5seed`
4. `rq2_clip_muon_no_wiseft_5seed`
5. `rq2_clip_muon_no_tau_5seed`

Each run uses seeds `42 43 44 45 46`, Stage 1 `5` epochs, Stage 2 `10`
epochs, batch size `16`, and checkpoint policy `none`.

## Commands

Dry run:

```cmd
cd /d C:\Users\USER\Desktop\SWAT
scripts\run_clip_rq2_muon_ablation.bat dryrun
```

Smoke check:

```cmd
cd /d C:\Users\USER\Desktop\SWAT
scripts\run_clip_rq2_muon_ablation.bat smoke
```

Full RQ2 ablation:

```cmd
cd /d C:\Users\USER\Desktop\SWAT
scripts\run_clip_rq2_muon_ablation.bat
```

The script calls:

```text
C:\Users\USER\anaconda3\envs\swat\python.exe
```

It does not require activating conda.

## Interpretation

The main comparison should use balanced accuracy and macro-F1. Overall accuracy
is secondary because the dataset is long-tailed.

Compare each ablation against the RQ2 full-reference artifact:

```text
artifacts/results/rq2_clip_muon_full_5seed
```

If removing a component reduces balanced accuracy or macro-F1, that component
supports the CLIP method. If removal improves results, the component should not
be claimed as necessary.

The older artifact `artifacts/results/paper_v1_clip_muon_5seed` remains useful
as historical evidence, but it should not be the primary RQ2 control because it
does not contain the new `stage1_raw_*` and `stage1_postprocess_*` fields.

## Sources

- SWAT:
  https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Few-Shot_Recognition_via_Stage-Wise_Retrieval-Augmented_Finetuning_CVPR_2025_paper.html
- CutMix:
  https://arxiv.org/abs/1905.04899
- WiSE-FT:
  https://arxiv.org/abs/2109.01903
- Balanced Softmax:
  https://papers.nips.cc/paper/2020/hash/2ba61cc3a8f44143e1f2f13b2b729ab3-Abstract.html
