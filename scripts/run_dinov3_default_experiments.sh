#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

COMMON_ARGS=(
  --metric-schema dinov3
  --script experiments/dinov3_baseline_2stage.py
  --checkpoint-policy none
  --epochs 5
  --stage2-epochs 20
  --bsz 32
  --eval-bsz 64
  --lr-classifier 1e-3
  --stage2-lr 1e-3
  --wd 1e-2
  --shots 16
  --loss-name BalancedSoftmax
  --no-cutmix
)

"$PYTHON_BIN" experiments/run_multi_seeds.py \
  --output-dir artifacts/results/paper_v1_dinov3_vits16_adamw_locked_5seed \
  "${COMMON_ARGS[@]}" \
  --optim AdamW \
  --lr-backbone 1e-6

"$PYTHON_BIN" experiments/run_multi_seeds.py \
  --output-dir artifacts/results/paper_v1_dinov3_vits16_muon_locked_5seed \
  "${COMMON_ARGS[@]}" \
  --optim Muon \
  --lr-backbone 1e-6
