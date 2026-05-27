# Current Task Context

Date: 2026-05-27
Workspace: C:\Users\USER\Desktop\SWAT

## Project Context

The project is being redirected from the original SWAT retrieval-augmented few-shot codebase toward an agricultural product recognition study on `data/tlu-states`.

The agreed Stage 1 label definition is folder-level recognition: each image folder under `data/tlu-states/images` is treated as one independent class.

## Current Request

1. Verify the new `swat` Conda environment.
2. Read the old author's codebase folder by folder.
3. Keep reusable source code and remove code unrelated to the current recognition project.
4. Rewrite `requirements.txt` for the new project.
5. Rewrite `REPO_SPEC.md`.
6. Read EDA output artifacts and write a Vietnamese dataset summary/spec.
7. Keep work sequential and avoid mixing tasks.

## Safety Rules

- Do not delete raw dataset files.
- Do not delete reusable training, model, data-loading, logging, augmentation, or optimizer code unless it is clearly retrieval-only.
- Prefer archiving or narrowly deleting old SWAT retrieval/paper artifacts.
- Run verification before claiming completion.

## Execution Notes

- Conda env `swat` is visible but currently empty: no env-local `python.exe` and no packages.
- Removed old retrieval-only and paper-only SWAT components after verifying paths were inside the workspace.
- Kept legacy reusable code: `main.py`, `testing.py`, and `utils/`.
- Updated project documentation toward folder-level agricultural recognition.
