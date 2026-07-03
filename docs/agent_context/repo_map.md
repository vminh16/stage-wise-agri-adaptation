# Project Map: Stage-Wise Agricultural Adaptation (SWAT Refactored)

This document provides a concise overview of the agricultural folder-level recognition research project. It catalogs the codebase structure, execution entry points, validation mechanisms, and experimental findings.

---

## 1. Project Purpose

The primary research objective is **Supervised Folder-Level Agricultural Recognition** using the local dataset [data/tlu-states](file:///c:/Users/USER/Desktop/SWAT/data/tlu-states).
- **Domain Adaptation:** Fine-tuning pre-trained vision models (such as CLIP, SigLIP, DINOv3, and ResNet50) using a multi-stage training recipe without external image retrieval.
- **Extreme Class Imbalance:** Handling a dataset where class sizes are heavily skewed (ranging from 43 to 1,501 images across 24 canonical classes/30 folders).
- **Optimizer Comparison:** Assessing the performance of the matrix-orthogonalizer optimizer **Muon** against standard **AdamW**.

---

## 2. Training Architecture & Execution Flow

The core training workflow of the project is split into four distinct phases, implemented in scripts like [clip_baseline_2stage.py](file:///c:/Users/USER/Desktop/SWAT/experiments/clip_baseline_2stage.py):

```mermaid
graph TD
    A[Phase 0: Cosine Similarity Init] --> B[Phase 1: Stage 1 Feature Adaptation]
    B --> C[Post-processing: WiSE-FT & Tau Norm]
    C --> D[Phase 2: Stage 2 Balanced Probing]
    D --> E[Phase 3: Final Test Evaluation]
```

### 🔹 Phase 0: Cosine Similarity Initialization
- **Goal**: Initialize the classification head weights using semantic representations.
- **Execution**: The text encoder generates embeddings for each class clean label using the template `"a photo of agricultural product [label_clean]"`.
- **Normalization**: The text embeddings are normalized:
  $$W_{init} = \frac{v}{\|v\|_2}$$
- **Linear Head**: Initialized as a bias-free linear layer [MyLinear](file:///c:/Users/USER/Desktop/SWAT/utils/models.py) with weights set to $W_{init}$.

### 🔹 Phase 1: Stage 1 Feature Adaptation (Fine-Tuning)
- **Goal**: Fine-tune the visual backbone to align its feature space with the agricultural target domain.
- **Grad configuration**: Visual parameters are set to `requires_grad = True`, while the text tower remains frozen.
- **Parameter Partitioning for Muon**:
  - **Muon parameters**: Restricted to hidden 2D weight matrices (dimensions $\ge 2$).
  - **AdamW parameters**: Applied to positional embeddings (`positional_embedding`, `class_embedding`) and 1D parameters (biases, layer norm weights).
- **CutMix Augmentation**: Applied with probability 0.5 (`beta=1.0`) to prevent overfitting.
- **Loss function**: [BalancedSoftmaxLoss](file:///c:/Users/USER/Desktop/SWAT/utils/losses.py) is used to scale loss logits dynamically based on the frequency counts of each class in the training split.
- **Best Checkpoint**: Visual and classifier weights are saved at the epoch achieving the highest validation accuracy.

### 🔹 Post-processing: WiSE-FT & Tau Normalization
- **WiSE-FT (Weight Interpolation)**: Combines pre-trained weight parameters ($\theta_0$) and adapted parameters ($\theta_1$) with coefficient $\alpha = 0.5$ to retain general representation structures:
  $$\theta_{final} = (1 - \alpha)\theta_0 + \alpha\theta_1$$
- **Tau Normalization**: Post-fine-tuning weights of the linear classifier head are scaled by their L2 norm raised to the power of $\tau$ ($\tau = 0.6$) to compress the logit scale difference between majority and minority classes:
  $$W \leftarrow \frac{W}{\|W\|_2^{\tau}}$$

### 🔹 Phase 2: Stage 2 Balanced Probing
- **Goal**: Re-train the decision boundary (classification head) under balanced few-shot data.
- **Grad configuration**: The visual encoder weights are completely frozen.
- **Balanced Subset Selection**: Randomly extracts exactly $K$-shot (default $K=16$) images per class from the training dataset to build a perfectly balanced support set.
- **Optimization**: Retrains the classifier head using standard **CrossEntropyLoss** with **AdamW** (LR `1e-3`) for 10-20 epochs.

---

## 3. Directory and File Structure

### 📁 Root Directory
- [GEMINI.md](file:///c:/Users/USER/Desktop/SWAT/GEMINI.md): Primary agent guidelines and context document.
- [config.yml](file:///c:/Users/USER/Desktop/SWAT/config.yml): Path configuration and legacy compatibility options.
- [requirements.txt](file:///c:/Users/USER/Desktop/SWAT/requirements.txt): Environment dependencies (PyTorch cu118, transformers, timm, open-clip-torch, etc.).
- [main.py](file:///c:/Users/USER/Desktop/SWAT/main.py): Legacy SWAT entry point.
- [testing.py](file:///c:/Users/USER/Desktop/SWAT/testing.py): Validation library helper from the legacy codebase.

### 📁 Datasets Component (`datasets/`)
- [tlu_states_dataset.py](file:///c:/Users/USER/Desktop/SWAT/datasets/tlu_states_dataset.py): PyTorch dataset subclass handling image resolution scaling, loading, and transformations.
- [tlu_states_manifest.py](file:///c:/Users/USER/Desktop/SWAT/datasets/tlu_states_manifest.py): Scans raw image folders to construct the dataset manifest (`path,label,class_id,origin,product,extension`).
- [tlu_states_splits.py](file:///c:/Users/USER/Desktop/SWAT/datasets/tlu_states_splits.py): Implements **Stratified Split** with strict data leakage cleaning (removing SHA-256 exact duplicates and grouping burst sequences using Perceptual Hashing/dHash Hamming distance $\le 1$).

### 📁 Experiments (`experiments/`)
- [clip_baseline_2stage.py](file:///c:/Users/USER/Desktop/SWAT/experiments/clip_baseline_2stage.py): The main 2-stage training harness for CLIP model adaptation (AdamW & Muon).
- [sigclip_baseline_2stage.py](file:///c:/Users/USER/Desktop/SWAT/experiments/sigclip_baseline_2stage.py): 2-stage training for SigLIP model adaptation.
- [dinov3_baseline_2stage.py](file:///c:/Users/USER/Desktop/SWAT/experiments/dinov3_baseline_2stage.py): 2-stage training and frozen probe for DINOv3 (`vit_small_patch16_dinov3.lvd1689m`).
- [resnet50_baseline_2stage.py](file:///c:/Users/USER/Desktop/SWAT/experiments/resnet50_baseline_2stage.py): 2-stage training for the classical ResNet50 CNN baseline.
- [rq3_prediction_analysis.py](file:///c:/Users/USER/Desktop/SWAT/experiments/rq3_prediction_analysis.py): Formulates predictions on the test set, computing Top-K accuracy, expected calibration error (ECE), confusion lists, and profiling inference latencies.
- [run_multi_seeds.py](file:///c:/Users/USER/Desktop/SWAT/experiments/run_multi_seeds.py): Automation runner executing experimental scripts across 5 seeds deterministically.

### 📁 Utilities (`utils/`)
Contains underlying helper code supporting models, dataloaders, loss functions, and optimizers:
- [optimizers.py](file:///c:/Users/USER/Desktop/SWAT/utils/optimizers.py): Custom **Muon** optimizer implementation and parameter partitioning.
- [losses.py](file:///c:/Users/USER/Desktop/SWAT/utils/losses.py): Custom loss implementations including [BalancedSoftmaxLoss](file:///c:/Users/USER/Desktop/SWAT/utils/losses.py).
- [dataloader.py](file:///c:/Users/USER/Desktop/SWAT/utils/dataloader.py): Data loading pipelines and samplers.
- [training.py](file:///c:/Users/USER/Desktop/SWAT/utils/training.py): Step loops for Stage-1 and Stage-2 probing.
- [models.py](file:///c:/Users/USER/Desktop/SWAT/utils/models.py): Model wrappers and classifier initialization interfaces.

### 📁 Research Context (`research/agri_recognition/`)
- [current_task_context.md](file:///c:/Users/USER/Desktop/SWAT/research/agri_recognition/current_task_context.md): Ongoing execution state, metadata statistics, and hyperparameter logs.
- [baseline_audit_context.md](file:///c:/Users/USER/Desktop/SWAT/research/agri_recognition/baseline_audit_context.md): Directives for first-executed baseline checks.
- [paper_readiness_audit_context.md](file:///c:/Users/USER/Desktop/SWAT/research/agri_recognition/paper_readiness_audit_context.md): Notes on data-leakage fixes and evaluation setups.

### 📁 Documentation (`docs/`)
- [research_specification.md](file:///c:/Users/USER/Desktop/SWAT/docs/research_specification.md): Complete scientific experiment design matrix (RQ1, RQ2, RQ3).
- **`docs/report/`**: Directory containing runbooks and the compiled results report [paper_v1_rq1_rq2_report.md](file:///c:/Users/USER/Desktop/SWAT/docs/report/paper_v1_rq1_rq2_report.md).

---

## 4. Entry Points

The experiment suite contains execution entry points located inside the `scripts/` folder:
1.  **DINOv3 Experiments**: Run using `bash scripts/run_dinov3_default_experiments.sh` to trigger default runs.
2.  **ResNet50 Experiments**: PowerShell script `scripts/run_resnet50_default_experiments.ps1`.
3.  **SigLIP Experiments**: Bat script `scripts/run_sigclip_default_experiments.bat`.
4.  **RQ2 Ablations (CLIP+Muon)**: Bat script `scripts/run_clip_rq2_muon_ablation.bat`.
5.  **RQ3 Analysis**: Bat script `scripts/run_rq3_clip_prediction.bat`.

---

## 5. Testing Suite (`tests/`)

There are 15 unit/integration tests running with `pytest`. They cover components end-to-end:
- [test_muon_optimizer.py](file:///c:/Users/USER/Desktop/SWAT/tests/test_muon_optimizer.py): Validates orthogonal parameter updates in the Muon optimizer.
- [test_tlu_states_splits.py](file:///c:/Users/USER/Desktop/SWAT/tests/test_tlu_states_splits.py): Ensures data splits are stratified and disjoint (path/SHA-256/dHash).
- Model adapter tests: [test_dinov3_adapter.py](file:///c:/Users/USER/Desktop/SWAT/tests/test_dinov3_adapter.py), [test_resnet50_adapter.py](file:///c:/Users/USER/Desktop/SWAT/tests/test_resnet50_adapter.py), and [test_sigclip_adapter.py](file:///c:/Users/USER/Desktop/SWAT/tests/test_sigclip_adapter.py).

---

## 6. Major Experimental Findings & Risks

### Findings (RQ1 & RQ2)
- **Frozen SSL Superiority**: Frozen DINOv3 (Phase 0) yields the strongest representation with **83.50% Macro-F1**, whereas Stage 1 fine-tuning degrades it.
- **Muon vs. AdamW**: Muon prevents representation collapse in multimodal models (CLIP & SigLIP) under heavy imbalance, boosting Macro-F1 by **+5.78% to +6.12%**. Conversely, Muon hurts CNN performance (ResNet50) due to 2D-flattening of convolutional kernels breaking spatial locality.
- **CutMix coarse patches**: Disabling CutMix in CLIP/SigLIP yields slightly better, more consistent scores due to the visual boundary mismatch introduced by large patch sizes ($32 \times 32$).

### Identified Risks
1.  **Extreme Logit Compression (Under-confidence)**: Retraining the classifier head in Stage 2 using 16-shot balanced data flattens predicted probabilities, yielding a low Mean Top-1 Confidence of **7.71%** and a high Expected Calibration Error (ECE) of **63.12%**. **Temperature Scaling** is required post-probing.
2.  **Cross-origin Confusion**: Error breakdowns show that models correctly classify products (e.g. Potatoes vs Apples) but frequently misclassify geographic origin metadata (e.g., mistaking `america_apple` for `newzealand_apple`).
3.  **Residual Leakage**: Though dHash threshold $\le 1$ removes consecutive burst frames, visual checks show similar scene sequences still exist in the dataset at larger distance thresholds, which may inflate metrics slightly.

---

## 7. Suggested Next Steps

1.  **Temperature Scaling Integration**: Implement a post-hoc calibration phase on the validation set before final evaluation on the test set.
2.  **Manual Burst Review**: Inspect remaining cross-split pairs with dHash distance $> 1$ to fully isolate scene sequences.
3.  **Paper Synthesis**: Compile the finalized tables and calibration curves from RQ1-3 into the final publication draft.
