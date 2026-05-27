# Agricultural Folder-Level Recognition Research Specification

Last verified: 2026-05-27 from local repository and public sources.

## 1. Research Position

This project adapts the SWAT codebase from **retrieval-augmented few-shot recognition** to **recognition-centered agricultural product classification**.

SWAT's original contribution is not copied directly. The original paper retrieves external pretraining images and uses a two-stage procedure: first fine-tune on mixed retrieved + few-shot data, then retrain the classifier on few-shot data to reduce domain gap and imbalance. In this project, the external retrieval component is removed because the assigned task is agricultural product recognition on the provided dataset. The reusable idea is the **stage-wise adaptation structure**, not the LAION retrieval pipeline.

Primary research title candidate:

> Stage-Wise Foundation Model Adaptation for Agricultural Folder-Level Recognition

## 2. Source Context

Verified public sources:

- SWAT paper: "Few-Shot Recognition via Stage-Wise Retrieval-Augmented Finetuning", CVPR 2025, pages 15086-15097: https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Few-Shot_Recognition_via_Stage-Wise_Retrieval-Augmented_Finetuning_CVPR_2025_paper.html
- SWAT arXiv: https://arxiv.org/abs/2406.11148
- CLIP official repository: https://github.com/openai/CLIP
- DINOv3 official page: https://ai.meta.com/research/dinov3/
- DINOv3 official repository: https://github.com/facebookresearch/dinov3
- DINOv3 arXiv: https://arxiv.org/abs/2508.10104
- AdamW PyTorch documentation: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- AdamW paper: https://arxiv.org/abs/1711.05101
- Muon official repository: https://github.com/KellerJordan/Muon

Local repository sources:

- `README.md`, `REPO_SPEC.md`, `main.py`, `utils/parser.py`, `utils/training.py`, `utils/dataloader.py`
- New dataset root: `data/tlu-states`

## 3. Dataset Context

The current `data/` directory has been replaced by the new dataset:

- `data/tlu-states/images`
- `data/tlu-states/annotations`
- `data/tlu-states/compositional-split-natural`
- `data/tlu-states-20260527T084608Z-3-001.zip`

Important git state:

- The old SWAT metadata folders under `data/` are currently marked as deleted.
- The new `data/tlu-states/` folder is untracked.
- The zip is ignored by the repository's `*.zip` ignore rule.

Observed dataset statistics:

- Image-like files: 6,325 total
  - `.jpg`: 6,147
  - `.jpeg`: 108
  - `.heic`: 51
  - `.png`: 19
- XML annotation files: 5,410
- YOLO-style `.txt` files: 2,703
- Other files include `.t7`, `.py`, and one `.mov`.

Image folder classes are compound labels that can be parsed into origin/state and product:

| Product | Raw origin/product folders | Image count |
| --- | --- | ---: |
| apple | america, china, chinese, japan, netherlands, newzealand, southafrica, vietnam, vietnamese | 1,874 |
| grape | america, china, chinese, japan, korea, southafrica, vietnam, vietnamese | 1,231 |
| orange | america, australia, china, chinese, japan, korea, vietnam, vietnamese | 580 |
| potato | china, dalat, other | 2,322 |
| strawberry | china, dalat | 318 |

The annotation XML sample uses object name `fruit`; the first 200 XML files parsed contain 704 `fruit` objects. Therefore XML annotations are useful for localization/cropping ablations, not as product labels.

The provided `compositional-split-natural/{train,val,test}_pairs.txt` files each contain the same five pairs:

- `china potato`
- `dalat potato`
- `other potato`
- `china strawberry`
- `dalat strawberry`

This split is not sufficient as the final classification split for all 30 raw folders. A reproducible split generator is required.

## 4. Problem Definition

### Primary Task: Folder-Level Class Recognition

Given an agricultural image, predict the raw folder class:

```text
america_apple, china-potato, dalat-strawberry, ...
```

This is the core task because the current Stage 1 decision is to treat each
folder under `data/tlu-states/images` as one independent class. The model
therefore predicts 30 classes.

### Secondary Analysis: Product-Level Grouping

Product labels are derived metadata:

```text
apple, grape, orange, potato, strawberry
```

They are used for grouped metrics and ablations, not as the main training label
for Stage 1.

### Optional Task: Origin/State Recognition

Given an image, predict only the origin/state component, for example:

```text
america, china, dalat, japan, vietnam
```

This is optional because the dataset contains semantically duplicated labels such as `china`/`chinese` and `vietnam`/`vietnamese`. It should be reported only after label normalization is documented.

## 5. Research Questions

### RQ1. Model Comparison

How do CLIP-first, DINOv3, and hybrid foundation-model approaches compare against conventional image classification baselines for folder-level agricultural recognition?

Required comparisons:

- CLIP zero-shot
- CLIP linear probing
- CLIP fine-tuning
- DINOv3 frozen-feature linear probing
- DINOv3 fine-tuning or adapter tuning
- Hybrid CLIP+DINOv3 late fusion
- Conventional baseline: ResNet50 or ConvNeXt-Tiny

Primary metrics:

- Accuracy
- Macro-F1
- Per-class recall
- Confusion matrix

### RQ2. Ablation Study

Which design choices are responsible for performance changes?

Required ablations:

- Backbone: CLIP vs DINOv3
- Optimizer: AdamW vs Muon where technically valid
- Training mode: frozen features vs fine-tuning
- Training schedule: single-stage vs stage-wise adaptation
- Input type: full image vs XML-bbox crop where annotations exist
- Data regime: full-data vs few-shot subsets

### RQ3. Practical Prediction

Can the trained model produce reliable predictions on realistic agricultural product images?

Required evaluation:

- Hold-out test accuracy and macro-F1
- Top-1 and top-3 predictions
- Confidence scores
- Failure analysis for lighting, background, occlusion, multiple objects, and visually similar products
- Inference time per image

## 6. Research Tracks

### Track A: CLIP First

Purpose: fastest baseline and closest reuse of the SWAT codebase.

Use CLIP/OpenCLIP image encoder and text prompts from class names. For product recognition, prompts should be simple and reproducible:

```text
a photo of an apple
a photo of grapes
a photo of an orange
a photo of a potato
a photo of a strawberry
```

For pair recognition, prompts can include origin/state:

```text
a photo of a china potato
a photo of a dalat strawberry
```

Expected implementation cost: low to medium.

Main code reuse:

- `utils/extras.py`
- `utils/prompt.py`
- `utils/models.py`
- `utils/training.py`
- `testing.py`

### Track B: DINOv3 Recognition

Purpose: main research candidate for agricultural product recognition.

DINOv3 is a stronger fit than CLIP when the task is visual recognition and class text prompts are not central. It should first be evaluated as a frozen feature extractor with a linear head. Fine-tuning should only be added after frozen-feature baselines are stable.

Expected implementation cost: medium to high.

Required changes:

- Add a model engine branch for DINOv3.
- Make classifier input dimension dynamic.
- Bypass CLIP text prompt dependency for DINOv3.
- Add DINOv3 feature extraction and training scripts.

### Track C: Hybrid CLIP + DINOv3

Purpose: strongest final system if Track A and Track B both work.

Recommended hybrid approach: late fusion.

- Compute CLIP logits.
- Compute DINOv3 classifier logits.
- Combine probabilities with a validation-tuned weight:

```text
P_final = alpha * P_DINOv3 + (1 - alpha) * P_CLIP
```

This avoids invasive architecture changes and gives a clean ablation over CLIP-only and DINOv3-only.

## 7. Optimizer Decision

Primary optimizer: AdamW.

Reason:

- Already supported in the SWAT repo.
- Stable for fine-tuning and classifier training.
- Official PyTorch implementation exists.

Secondary optimizer: Muon as ablation.

Constraint:

- Muon should not be used blindly for all parameters.
- The Muon repository recommends Muon for hidden weights and AdamW-style optimization for other parameters such as heads, embeddings, gains, and biases.
- Therefore Muon is suitable only after AdamW baselines are complete.

## 8. How This Reuses SWAT Without Misrepresenting It

Do not claim the new method is SWAT unchanged.

Correct framing:

- SWAT motivates a stage-wise adaptation strategy for few-shot recognition.
- This project removes retrieval because the target assignment is agricultural recognition.
- The new contribution is adapting the stage-wise idea to agricultural product recognition using CLIP, DINOv3, and hybrid foundation-model recognition.

Incorrect framing:

- "We use SWAT retrieval" if no LAION/external retrieval is used.
- "Recognition replaces retrieval" without explaining the new supervised recognition formulation.

## 9. Expected Paper Structure

1. Introduction
   - Agricultural product recognition problem.
   - Challenge: limited domain-specific labeled data, class imbalance, origin/product variation.
   - Motivation from SWAT: stage-wise adaptation can improve foundation model transfer.

2. Related Work
   - Few-shot recognition and SWAT.
   - CLIP/OpenCLIP for zero-shot and linear-probe recognition.
   - DINOv3/self-supervised vision foundation models.
   - Optimizers for fine-tuning: AdamW and Muon.

3. Dataset
   - Describe `tlu-states`.
   - Report 6,325 images, 5 products, 30 raw origin-product folders, 5,410 XML annotations.
   - Explain split construction.

4. Method
   - CLIP-first baseline.
   - DINOv3 recognition.
   - Hybrid late fusion.
   - Stage-wise adaptation without retrieval.

5. Experiments
   - RQ1 model comparison.
   - RQ2 ablations.
   - RQ3 practical prediction.

6. Results and Discussion
   - Aggregate metrics.
   - Per-class analysis.
   - Failure cases.
   - Deployment feasibility.

7. Conclusion
   - Summarize best model and limitations.

## 10. Success Criteria

The project is ready for paper writing when it has:

- A reproducible split generator for `tlu-states`.
- At least one stable CLIP baseline.
- At least one stable DINOv3 baseline.
- One hybrid run or a justified decision not to use hybrid.
- A completed ablation table.
- A practical prediction demo or batch inference script.
- Clear logs and result CSV files for all reported numbers.
