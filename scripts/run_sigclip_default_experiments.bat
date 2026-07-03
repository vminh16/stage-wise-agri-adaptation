@echo off
setlocal
set PYTHONUTF8=1

REM Run from the repository root: C:\Users\USER\Desktop\SWAT
REM NOTE: If you encounter "ModuleNotFoundError" in this script, you can replace
REM "python" below with the absolute path: "C:\Users\USER\AppData\Local\Programs\Python\Python311\python.exe"

cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\sigclip_baseline_2stage.py ^
  --metric-schema sigclip ^
  --output-dir artifacts\results\imagewoof_sigclip_adamw_5seed ^
  --root data\imagewoof_subset ^
  --train-csv data\imagewoof_subset\splits\train.csv ^
  --val-csv data\imagewoof_subset\splits\val.csv ^
  --test-csv data\imagewoof_subset\splits\test.csv ^
  --split-metadata data\imagewoof_subset\splits\split_metadata.json ^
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
  --output-dir artifacts\results\imagewoof_sigclip_muon_5seed ^
  --root data\imagewoof_subset ^
  --train-csv data\imagewoof_subset\splits\train.csv ^
  --val-csv data\imagewoof_subset\splits\val.csv ^
  --test-csv data\imagewoof_subset\splits\test.csv ^
  --split-metadata data\imagewoof_subset\splits\split_metadata.json ^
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
