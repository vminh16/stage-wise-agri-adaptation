@echo off
setlocal
set PYTHONUTF8=1

REM Run from the repository root: C:\Users\USER\Desktop\SWAT
REM NOTE: If you encounter "ModuleNotFoundError" in this script, you can replace
REM "python" below with the absolute path: "C:\Users\USER\AppData\Local\Programs\Python\Python311\python.exe"

cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\resnet50_baseline_2stage.py ^
  --metric-schema resnet50 ^
  --output-dir artifacts\results\imagewoof_resnet50_adamw_5seed ^
  --root data\imagewoof_subset ^
  --train-csv data\imagewoof_subset\splits\train.csv ^
  --val-csv data\imagewoof_subset\splits\val.csv ^
  --test-csv data\imagewoof_subset\splits\test.csv ^
  --split-metadata data\imagewoof_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim AdamW ^
  --epochs 10 ^
  --stage2-epochs 20 ^
  --bsz 32 ^
  --eval-bsz 64 ^
  --lr-backbone 1e-5 ^
  --lr-classifier 1e-3 ^
  --stage2-lr 1e-3 ^
  --wd 1e-2 ^
  --shots 16 ^
  --loss-name BalancedSoftmax ^
  --no-cutmix

if errorlevel 1 exit /b %errorlevel%

cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\resnet50_baseline_2stage.py ^
  --metric-schema resnet50 ^
  --output-dir artifacts\results\imagewoof_resnet50_muon_5seed ^
  --root data\imagewoof_subset ^
  --train-csv data\imagewoof_subset\splits\train.csv ^
  --val-csv data\imagewoof_subset\splits\val.csv ^
  --test-csv data\imagewoof_subset\splits\test.csv ^
  --split-metadata data\imagewoof_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim Muon ^
  --epochs 10 ^
  --stage2-epochs 20 ^
  --bsz 32 ^
  --eval-bsz 64 ^
  --lr-backbone 1e-5 ^
  --lr-classifier 1e-3 ^
  --stage2-lr 1e-3 ^
  --wd 1e-2 ^
  --shots 16 ^
  --loss-name BalancedSoftmax ^
  --no-cutmix

exit /b %errorlevel%
