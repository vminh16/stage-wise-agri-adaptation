# Agricultural Product Recognition

This repository is being refactored from the original SWAT codebase into a
recognition-focused research project for the `data/tlu-states` agricultural
dataset.

The current research direction is:

- use CLIP/OpenCLIP first;
- keep DINOv3 and CLIP-DINO hybrid experiments for later stages;
- use AdamW as the default optimizer;
- replace retrieval-augmented few-shot training with folder-level image
  recognition;
- treat each folder in `data/tlu-states/images` as one independent class.

## Current Dataset Decision

Stage 1 uses raw folder labels as the class labels. Product-level labels
(`apple`, `grape`, `orange`, `potato`, `strawberry`) are analysis metadata, not
the primary training target.

EDA artifacts are stored in:

```text
research/agri_recognition/eda/outputs/
```

Primary notebook:

```text
research/agri_recognition/eda/tlu_states_dataset_eda.ipynb
```

## Environment

The intended Conda environment name is `swat`. It must contain Python before
installing Python packages:

```powershell
conda activate swat
python -m pip install -U pip
python -m pip install -r requirements.txt
```

If `conda run -n swat python` resolves to a Python outside the Conda env, the
env is incomplete and should be recreated or initialized with Python.

## Kept From Original SWAT

The following files are retained as reusable reference code:

- `main.py`
- `testing.py`
- `utils/`

They are not yet the clean Stage 1 entrypoint. The next implementation step is
to build a focused folder-class recognition pipeline around the TLU States
dataset and reuse only the needed model, optimizer, loss, logging, transform,
and evaluation patterns.

## Removed From Original SWAT

LAION retrieval code, paper plotting scripts, batch shell scripts, backup upload
scripts, old benchmark dataset preparation scripts, and old SWAT dataset/env
documentation were removed to avoid confusing this project with the original
retrieval-augmented few-shot workflow.
