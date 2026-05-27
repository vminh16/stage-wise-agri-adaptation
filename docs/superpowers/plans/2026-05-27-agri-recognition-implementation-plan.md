# Agricultural Product Recognition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible CLIP-first, DINOv3, and hybrid experimental pipeline for agricultural product recognition on `data/tlu-states`.

**Architecture:** Keep the SWAT training/evaluation conventions where useful, but isolate new dataset preparation and recognition experiments from the original LAION retrieval pipeline. Add CLIP-first experiments first, then DINOv3 support, then late-fusion hybrid evaluation.

**Tech Stack:** Python, PyTorch, torchvision, OpenCLIP/OpenAI CLIP, DINOv3 via official PyTorch/timm/Hugging Face route after environment verification, AdamW, optional Muon, pandas/sklearn-style metrics if added.

---

## File Map

- Create `research/agri_recognition/dataset_audit.py`: audit `data/tlu-states` and print dataset counts.
- Create `research/agri_recognition/prepare_tlu_states.py`: generate SWAT-compatible split files and class maps.
- Create `research/agri_recognition/README.md`: document generated dataset files and experiment commands.
- Create `data/tlu-states-recognition/`: generated metadata only; do not copy raw images here.
- Modify `utils/datasets/dataset_utils.py`: register `tlu-states-product` and `tlu-states-pair` class counts.
- Modify `utils/prompt.py`: add prompt template entries for `tlu-states-product` and `tlu-states-pair`.
- Modify `utils/parser.py`: allow new dataset names and recognition data source.
- Create `scripts/run_tlu_clip_zeroshot.sh`: CLIP zero-shot baseline.
- Create `scripts/run_tlu_clip_linear.sh`: CLIP frozen-feature/linear baseline.
- Create `scripts/run_tlu_clip_finetune.sh`: CLIP fine-tuning baseline.
- Create `utils/dinov3_engine.py`: DINOv3 loading and feature interface.
- Modify `utils/extras.py` or add an engine adapter so `model_cfg=dinov3_*` can be routed cleanly.
- Create `scripts/run_tlu_dinov3_linear.sh`: DINOv3 frozen-feature baseline.
- Create `scripts/run_tlu_dinov3_finetune.sh`: DINOv3 fine-tuning or adapter baseline.
- Create `research/agri_recognition/hybrid_late_fusion.py`: combine CLIP and DINOv3 predictions.
- Create `research/agri_recognition/evaluate_predictions.py`: metric reporting and confusion matrix.
- Create `research/agri_recognition/predict_one.py`: practical prediction script.

## Phase 0: Preserve Current State

- [ ] **Step 0.1: Inspect git status before any code work**

Run:

```powershell
git status --short
```

Expected:

```text
 D data/...
?? REPO_SPEC.md
?? data/tlu-states/
?? docs/
```

Decision:

- Do not revert the user's dataset changes.
- Do not stage old SWAT `data/*` deletions unless the user explicitly wants a commit.
- Treat `data/tlu-states/` as local raw data.

## Phase 1: Dataset Audit and Split Generation

### Task 1: Add Dataset Audit Script

**Files:**

- Create: `research/agri_recognition/dataset_audit.py`

- [ ] **Step 1.1: Create the script**

Implementation requirements:

- Read `data/tlu-states/images`.
- Count image files by extension.
- Parse class folder names using either `_` or `-`.
- Output product counts and pair counts.
- Count XML files under `data/tlu-states/annotations`.
- Do not write output files.

- [ ] **Step 1.2: Run audit**

Run:

```powershell
python research/agri_recognition/dataset_audit.py --root data/tlu-states
```

Expected output includes:

```text
products: apple, grape, orange, potato, strawberry
total_images: 6325
xml_annotations: 5410
```

### Task 2: Generate Recognition Metadata

**Files:**

- Create: `research/agri_recognition/prepare_tlu_states.py`
- Create: `data/tlu-states-recognition/product/train.txt`
- Create: `data/tlu-states-recognition/product/val.txt`
- Create: `data/tlu-states-recognition/product/test.txt`
- Create: `data/tlu-states-recognition/pair/train.txt`
- Create: `data/tlu-states-recognition/pair/val.txt`
- Create: `data/tlu-states-recognition/pair/test.txt`
- Create: `data/tlu-states-recognition/product/classes.json`
- Create: `data/tlu-states-recognition/pair/classes.json`

- [ ] **Step 2.1: Define label policy**

Product labels:

```json
{
  "0": "apple",
  "1": "grape",
  "2": "orange",
  "3": "potato",
  "4": "strawberry"
}
```

Pair labels:

- Use raw folder names as labels for reproducibility.
- Do not merge `china` with `chinese` or `vietnam` with `vietnamese` in the first pass.

- [ ] **Step 2.2: Write split generator**

Implementation requirements:

- Stratified split per raw folder.
- Default split: 70% train, 15% val, 15% test.
- Seed: `1`.
- Output line format compatible with SWAT:

```text
relative/path/from/data/tlu-states/images label_id 1
```

- [ ] **Step 2.3: Run split generator**

Run:

```powershell
python research/agri_recognition/prepare_tlu_states.py --root data/tlu-states --out data/tlu-states-recognition --seed 1
```

Expected:

```text
wrote product/train.txt
wrote product/val.txt
wrote product/test.txt
wrote pair/train.txt
wrote pair/val.txt
wrote pair/test.txt
```

- [ ] **Step 2.4: Verify no raw images were copied**

Run:

```powershell
Get-ChildItem -LiteralPath data\tlu-states-recognition -Recurse -File | Group-Object Extension
```

Expected:

- Only `.txt` and `.json` files.

## Phase 2: CLIP-First Experiments

### Task 3: Register Dataset in SWAT Parser and Prompt System

**Files:**

- Modify: `utils/datasets/dataset_utils.py`
- Modify: `utils/parser.py`
- Modify: `utils/prompt.py`

- [ ] **Step 3.1: Add class counts**

Add:

```python
'tlu-states-product': 5,
'tlu-states-pair': 30,
```

- [ ] **Step 3.2: Add parser dataset choices**

Add dataset choices:

```python
'tlu-states-product', 'tlu-states-pair'
```

- [ ] **Step 3.3: Add metadata path routing**

For these datasets, route `args.dataset_root` to `data/tlu-states-recognition/product` or `data/tlu-states-recognition/pair`, and route image root to `data/tlu-states/images`.

- [ ] **Step 3.4: Add prompt templates**

Product prompts:

```python
tlu_states_product_templates = [
    'a photo of a {}.',
    'a photo of fresh {}.',
    'a close-up photo of {}.'
]
```

Pair prompts:

```python
tlu_states_pair_templates = [
    'a photo of {}.',
    'a close-up photo of {}.'
]
```

### Task 4: Run CLIP Zero-Shot

**Files:**

- Create: `scripts/run_tlu_clip_zeroshot.sh`

- [ ] **Step 4.1: Add script**

Command body:

```bash
python main.py \
  --dataset tlu-states-product \
  --method zeroshot \
  --data_source fewshot \
  --cls_init REAL-Prompt \
  --shots 16 \
  --seed 1 \
  --epochs 0 \
  --bsz 32 \
  --log_mode both \
  --model_cfg vitb32_openclip_laion400m \
  --folder output/tlu_clip_zeroshot
```

- [ ] **Step 4.2: Run script**

Run:

```powershell
bash scripts/run_tlu_clip_zeroshot.sh
```

Expected:

- A CSV-like final line is printed.
- Logs under `output/tlu_clip_zeroshot`.

### Task 5: Run CLIP Linear Probe and Fine-Tune

**Files:**

- Create: `scripts/run_tlu_clip_linear.sh`
- Create: `scripts/run_tlu_clip_finetune.sh`

- [ ] **Step 5.1: Linear probe command**

Use:

```bash
python main.py \
  --dataset tlu-states-product \
  --method probing \
  --data_source fewshot \
  --cls_init REAL-Prompt \
  --shots 16 \
  --seed 1 \
  --epochs 10 \
  --bsz 32 \
  --log_mode both \
  --model_cfg vitb32_openclip_laion400m \
  --check_zeroshot \
  --pre_extracted \
  --recal_fea \
  --skip_stage2 \
  --folder output/tlu_clip_linear
```

- [ ] **Step 5.2: Fine-tune command**

Use:

```bash
python main.py \
  --dataset tlu-states-product \
  --method finetune \
  --data_source fewshot \
  --cls_init REAL-Prompt \
  --shots 16 \
  --seed 1 \
  --epochs 30 \
  --bsz 32 \
  --log_mode both \
  --model_cfg vitb32_openclip_laion400m \
  --folder output/tlu_clip_finetune
```

## Phase 3: DINOv3 Experiments

### Task 6: Add DINOv3 Engine

**Files:**

- Create: `utils/dinov3_engine.py`
- Modify: `utils/models.py`
- Modify: `utils/optimizers.py`
- Modify: `utils/training.py` only if CLIP-specific calls block DINOv3.

- [ ] **Step 6.1: Define DINOv3 wrapper contract**

Wrapper must expose:

```python
encode_image(images: torch.Tensor) -> torch.Tensor
```

The returned features must be L2-normalized before classifier use, matching CLIP feature behavior.

- [ ] **Step 6.2: Start with frozen-feature linear probe**

Do not full fine-tune DINOv3 until feature extraction and linear probing are stable.

- [ ] **Step 6.3: Validate feature dimension dynamically**

The classifier head must use `feature_dim` from actual model output, not hardcoded `512`.

### Task 7: Run DINOv3 Linear and Fine-Tune

**Files:**

- Create: `scripts/run_tlu_dinov3_linear.sh`
- Create: `scripts/run_tlu_dinov3_finetune.sh`

- [ ] **Step 7.1: Linear run**

Expected command shape:

```bash
python main.py \
  --dataset tlu-states-product \
  --method probing \
  --data_source fewshot \
  --cls_init random \
  --shots 16 \
  --seed 1 \
  --epochs 10 \
  --bsz 32 \
  --model_cfg dinov3_vits16 \
  --pre_extracted \
  --recal_fea \
  --skip_stage2 \
  --folder output/tlu_dinov3_linear
```

- [ ] **Step 7.2: Fine-tune run**

Expected command shape:

```bash
python main.py \
  --dataset tlu-states-product \
  --method finetune \
  --data_source fewshot \
  --cls_init random \
  --shots 16 \
  --seed 1 \
  --epochs 30 \
  --bsz 16 \
  --model_cfg dinov3_vits16 \
  --folder output/tlu_dinov3_finetune
```

## Phase 4: Optimizer Ablation

### Task 8: Add Muon as Optional Optimizer

**Files:**

- Modify: `utils/optimizers.py`
- Create: `scripts/run_tlu_dinov3_muon.sh`

- [ ] **Step 8.1: Keep AdamW default**

No existing AdamW behavior should change.

- [ ] **Step 8.2: Add Muon parameter grouping**

Policy:

- Use Muon only for hidden weight tensors with `ndim >= 2`.
- Use AdamW-compatible auxiliary optimizer for classifier head, bias, norm, embedding, and scalar parameters.

- [ ] **Step 8.3: Compare AdamW vs Muon**

Report:

- Accuracy
- Macro-F1
- Training time
- Stability: NaN count, failed runs, divergence.

## Phase 5: Ablations and Hybrid

### Task 9: Full Image vs XML Crop Ablation

**Files:**

- Create: `research/agri_recognition/prepare_bbox_crops.py`
- Create metadata under: `data/tlu-states-recognition/product_crops`

- [ ] **Step 9.1: Parse XML bounding boxes**

Use XML `bndbox` coordinates.

- [ ] **Step 9.2: Generate crop metadata or derived crop images**

Preferred first pass:

- Generate derived crop images under ignored output directory, not committed.
- Keep metadata in `data/tlu-states-recognition`.

- [ ] **Step 9.3: Run CLIP and DINOv3 on crop inputs**

Compare against full-image inputs.

### Task 10: Hybrid Late Fusion

**Files:**

- Create: `research/agri_recognition/hybrid_late_fusion.py`

- [ ] **Step 10.1: Save logits for CLIP and DINOv3**

Each model should write:

```json
{
  "image_path": "...",
  "label": 0,
  "logits": [0.1, 0.2, 0.3, 0.4, 0.5]
}
```

- [ ] **Step 10.2: Tune fusion weight on validation set**

Search:

```text
alpha in [0.0, 0.1, 0.2, ..., 1.0]
```

Use:

```text
P_final = alpha * P_DINOv3 + (1 - alpha) * P_CLIP
```

- [ ] **Step 10.3: Evaluate final hybrid on test set**

Report alpha, accuracy, macro-F1, per-class recall.

## Phase 6: Practical Prediction and Paper Tables

### Task 11: Prediction Script

**Files:**

- Create: `research/agri_recognition/predict_one.py`

- [ ] **Step 11.1: Predict a single image**

CLI:

```powershell
python research/agri_recognition/predict_one.py --image path/to/image.jpg --checkpoint path/to/model.pth --model dinov3
```

Output:

```text
top1: potato, confidence=0.91
top3: potato=0.91, apple=0.04, orange=0.03
latency_ms: 18.4
```

### Task 12: Paper Result Tables

**Files:**

- Create: `research/agri_recognition/collect_results.py`
- Create generated table files under ignored `results/tlu_states/`

- [ ] **Step 12.1: Create RQ1 table**

Rows:

- ResNet50
- CLIP zero-shot
- CLIP linear
- CLIP fine-tune
- DINOv3 linear
- DINOv3 fine-tune
- Hybrid late fusion

Columns:

- Accuracy
- Macro-F1
- Per-class average recall
- Params trained
- Latency

- [ ] **Step 12.2: Create RQ2 ablation table**

Rows:

- AdamW vs Muon
- Full image vs bbox crop
- Frozen vs fine-tuned
- Single-stage vs stage-wise
- Full-data vs few-shot

- [ ] **Step 12.3: Create RQ3 practical prediction summary**

Rows:

- Correct high-confidence examples
- Incorrect high-confidence examples
- Low-confidence ambiguous examples
- Multiple-object examples

## Verification Gates

- [ ] Dataset audit reproduces the known 6,325 image-like files.
- [ ] Generated metadata contains no raw image copies.
- [ ] CLIP zero-shot runs end-to-end.
- [ ] CLIP linear or fine-tune produces a result row and saved confusion matrix.
- [ ] DINOv3 frozen-feature run produces a result row.
- [ ] AdamW baseline exists before Muon ablation.
- [ ] Hybrid is evaluated only after both CLIP and DINOv3 logits are available.
- [ ] Paper tables are generated from saved result files, not hand-copied numbers.

## Execution Recommendation

Execute in this order:

1. Phase 1 dataset metadata.
2. Phase 2 CLIP-first baseline.
3. Phase 3 DINOv3 frozen-feature baseline.
4. Phase 4 optimizer ablation.
5. Phase 5 crop and hybrid ablations.
6. Phase 6 prediction demo and paper tables.

Do not start DINOv3 full fine-tuning before the frozen DINOv3 linear probe works.

