@echo off
setlocal
set PYTHONUTF8=1

REM Run from the repository root: C:\Users\USER\Desktop\SWAT
REM This file uses conda run so it does not depend on PowerShell activation.

cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\sigclip_baseline_2stage.py ^
    ^
  --output-dir artifacts\results\paper_v1_sigclip_adamw_5seed ^
  --checkpoint-policy none ^
  --optim AdamW ^
  --epochs 5 ^
  --stage2-epochs 10 ^
  --bsz 16 ^
  --eval-bsz 32 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-4 ^
  --stage2-lr 1e-3

if errorlevel 1 exit /b %errorlevel%

cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\sigclip_baseline_2stage.py ^
  --metric-schema sigclip ^
  --output-dir artifacts\results\paper_v1_sigclip_muon_5seed ^
  --checkpoint-policy none ^
  --optim Muon ^
  --epochs 5 ^
  --stage2-epochs 10 ^
  --bsz 16 ^
  --eval-bsz 32 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-4 ^
  --stage2-lr 1e-3

exit /b %errorlevel%
