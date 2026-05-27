# Stage 1 Folder Recognition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean Stage 1 pipeline for 30-class folder-level agricultural recognition on `data/tlu-states`.

**Architecture:** Create a new focused pipeline under `research/agri_recognition/` and reuse legacy SWAT code only where useful. The first executable path should generate a manifest, split the dataset, run CLIP zero-shot, then run CLIP linear probing/fine-tuning.

**Tech Stack:** Python 3.11, PyTorch, torchvision, OpenCLIP, OpenAI CLIP, scikit-learn, pandas, matplotlib, Jupyter.

---

### Task 1: Initialize the `swat` Conda Environment

**Files:**
- Read: `requirements.txt`

- [ ] **Step 1: Verify env contains Python**

Run:

```powershell
conda run -n swat python -c "import sys; print(sys.executable)"
```

Expected: output path must be under `C:\Users\USER\anaconda3\envs\swat`.

- [ ] **Step 2: Install Python if env is empty**

Run:

```powershell
conda install -n swat python=3.11 -y
```

Expected: `C:\Users\USER\anaconda3\envs\swat\python.exe` exists.

- [ ] **Step 3: Install project requirements**

Run:

```powershell
conda run -n swat python -m pip install -U pip
conda run -n swat python -m pip install -r requirements.txt
```

Expected: PyTorch, torchvision, OpenCLIP, OpenAI CLIP, timm, notebook tools, and EDA libraries import successfully.

### Task 2: Create Dataset Manifest Builder

**Files:**
- Create: `research/agri_recognition/datasets/__init__.py`
- Create: `research/agri_recognition/datasets/tlu_states_manifest.py`
- Create: `tests/test_tlu_states_manifest.py`

- [ ] **Step 1: Write tests for folder parsing and manifest rows**

Test behavior:

```python
from pathlib import Path

from research.agri_recognition.datasets.tlu_states_manifest import build_manifest


def test_build_manifest_uses_folder_as_label(tmp_path):
    image_dir = tmp_path / "images" / "china-potato"
    image_dir.mkdir(parents=True)
    (image_dir / "a.jpg").write_bytes(b"")

    rows = build_manifest(tmp_path / "images")

    assert rows[0]["label"] == "china-potato"
    assert rows[0]["origin"] == "china"
    assert rows[0]["product"] == "potato"
    assert rows[0]["class_id"] == 0
```

- [ ] **Step 2: Implement manifest generation**

Implementation must:

- scan `data/tlu-states/images`;
- include only image extensions;
- sort labels deterministically;
- assign integer `class_id`;
- keep `origin` and `product` metadata.

- [ ] **Step 3: Write manifest artifact**

Output:

```text
research/agri_recognition/artifacts/tlu_states_manifest.csv
```

### Task 3: Create Stratified Split Builder

**Files:**
- Create: `research/agri_recognition/datasets/tlu_states_splits.py`
- Create: `tests/test_tlu_states_splits.py`

- [ ] **Step 1: Test non-overlapping stratified splits**

Assertions:

- train/val/test paths are disjoint;
- every class appears in train;
- val/test contain class coverage when class size permits;
- split is deterministic for the same seed.

- [ ] **Step 2: Implement split generator**

Default policy:

```text
train=0.70
val=0.15
test=0.15
seed=42
```

Output files:

```text
research/agri_recognition/artifacts/splits/train.csv
research/agri_recognition/artifacts/splits/val.csv
research/agri_recognition/artifacts/splits/test.csv
```

### Task 4: CLIP Zero-Shot Baseline

**Files:**
- Create: `research/agri_recognition/experiments/clip_zeroshot.py`
- Create: `research/agri_recognition/evaluation/metrics.py`
- Create: `tests/test_agri_metrics.py`

- [ ] **Step 1: Implement reusable metrics**

Metrics:

- top-1 accuracy;
- macro-F1;
- balanced accuracy;
- per-class recall;
- confusion matrix.

- [ ] **Step 2: Implement prompt templates**

Start with three templates:

```text
a photo of {label}
a photo of agricultural product {label}
a close-up photo of {label}
```

Use normalized folder label text for prompts, replacing `_` and `-` with spaces.

- [ ] **Step 3: Run zero-shot on the test split**

Output:

```text
output/agri_recognition/clip_zeroshot/metrics.json
output/agri_recognition/clip_zeroshot/confusion_matrix.csv
```

### Task 5: CLIP Linear Probing

**Files:**
- Create: `research/agri_recognition/experiments/clip_linear_probe.py`
- Reuse: `utils/models.py`
- Reuse: `utils/optimizers.py`
- Reuse: `utils/logger.py`

- [ ] **Step 1: Extract frozen image features**

Cache features per split under:

```text
output/agri_recognition/features/
```

- [ ] **Step 2: Train linear head with AdamW**

Default:

```text
epochs=50
batch_size=32
lr=1e-3
weight_decay=1e-2
```

- [ ] **Step 3: Evaluate test split**

Use the same metrics as Task 4.

### Task 6: Fine-Tuning And Ablations

**Files:**
- Create: `research/agri_recognition/experiments/clip_finetune.py`
- Create: `research/agri_recognition/experiments/ablation_runner.py`

- [ ] **Step 1: Fine-tune CLIP visual encoder with AdamW**

Compare against zero-shot and linear probing.

- [ ] **Step 2: Run ablations**

Minimum ablations:

- prompt template ablation;
- frozen backbone versus fine-tuned backbone;
- full image versus XML crop when annotations exist;
- class-balanced loss versus standard CE.

### Task 7: Paper-Oriented Result Table

**Files:**
- Create: `research/agri_recognition/reporting/results_table.py`

- [ ] **Step 1: Aggregate experiment metrics**

Input:

```text
output/agri_recognition/**/metrics.json
```

Output:

```text
output/agri_recognition/results_summary.csv
```

- [ ] **Step 2: Produce paper-ready tables**

Tables must answer:

- comparison with other models;
- ablation study;
- practical prediction performance.
