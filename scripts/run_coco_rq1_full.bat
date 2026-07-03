@echo off
setlocal
set PYTHONUTF8=1

REM Run from the repository root: C:\Users\USER\Desktop\SWAT
REM NOTE: If you encounter "ModuleNotFoundError" in this script, you can replace
REM "python" below with the absolute path: "C:\Users\USER\AppData\Local\Programs\Python\Python311\python.exe"

echo =====================================================================
echo [SWAT] Running full COCO RQ1 Experiments Sweep (8 configurations)
echo =====================================================================

REM ---------------------------------------------------------------------
REM PART 1: ResNet50 (Traditional Supervised CNN)
REM ---------------------------------------------------------------------
echo.
echo [1/8] Running ResNet50 + AdamW on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\resnet50_baseline_2stage.py ^
  --metric-schema resnet50 ^
  --output-dir artifacts\results\coco_resnet50_adamw_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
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

if errorlevel 1 goto :error

echo.
echo [2/8] Running ResNet50 + Muon on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\resnet50_baseline_2stage.py ^
  --metric-schema resnet50 ^
  --output-dir artifacts\results\coco_resnet50_muon_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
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

if errorlevel 1 goto :error


REM ---------------------------------------------------------------------
REM PART 2: CLIP (Multimodal Contrastive ViT)
REM ---------------------------------------------------------------------
echo.
echo [3/8] Running CLIP + AdamW on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\clip_baseline_2stage.py ^
  --metric-schema clip ^
  --output-dir artifacts\results\coco_clip_adamw_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim AdamW ^
  --epochs 5 ^
  --stage2-epochs 10 ^
  --bsz 16 ^
  --eval-bsz 32 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-4 ^
  --stage2-lr 1e-3

if errorlevel 1 goto :error

echo.
echo [4/8] Running CLIP + Muon on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\clip_baseline_2stage.py ^
  --metric-schema clip ^
  --output-dir artifacts\results\coco_clip_muon_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim Muon ^
  --epochs 5 ^
  --stage2-epochs 10 ^
  --bsz 16 ^
  --eval-bsz 32 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-4 ^
  --stage2-lr 1e-3

if errorlevel 1 goto :error


REM ---------------------------------------------------------------------
REM PART 3: SigLIP (Multimodal Contrastive ViT)
REM ---------------------------------------------------------------------
echo.
echo [5/8] Running SigLIP + AdamW on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\sigclip_baseline_2stage.py ^
  --metric-schema sigclip ^
  --output-dir artifacts\results\coco_sigclip_adamw_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim AdamW ^
  --epochs 5 ^
  --stage2-epochs 10 ^
  --bsz 16 ^
  --eval-bsz 32 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-4 ^
  --stage2-lr 1e-3

if errorlevel 1 goto :error

echo.
echo [6/8] Running SigLIP + Muon on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\sigclip_baseline_2stage.py ^
  --metric-schema sigclip ^
  --output-dir artifacts\results\coco_sigclip_muon_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim Muon ^
  --epochs 5 ^
  --stage2-epochs 10 ^
  --bsz 16 ^
  --eval-bsz 32 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-4 ^
  --stage2-lr 1e-3

if errorlevel 1 goto :error


REM ---------------------------------------------------------------------
REM PART 4: DINOv3 (Self-Supervised proposed champion)
REM ---------------------------------------------------------------------
echo.
echo [7/8] Running DINOv3 + AdamW on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\dinov3_baseline_2stage.py ^
  --metric-schema dinov3 ^
  --output-dir artifacts\results\coco_dinov3_adamw_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim AdamW ^
  --epochs 5 ^
  --stage2-epochs 20 ^
  --bsz 32 ^
  --eval-bsz 64 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-3 ^
  --stage2-lr 1e-3 ^
  --wd 1e-2 ^
  --shots 16 ^
  --loss-name BalancedSoftmax ^
  --no-cutmix

if errorlevel 1 goto :error

echo.
echo [8/8] Running DINOv3 + Muon on COCO dataset...
cmd /c python experiments\run_multi_seeds.py ^
  --script experiments\dinov3_baseline_2stage.py ^
  --metric-schema dinov3 ^
  --output-dir artifacts\results\coco_dinov3_muon_5seed ^
  --root data\coco_subset ^
  --train-csv data\coco_subset\splits\train.csv ^
  --val-csv data\coco_subset\splits\val.csv ^
  --test-csv data\coco_subset\splits\test.csv ^
  --split-metadata data\coco_subset\splits\split_metadata.json ^
  --checkpoint-policy none ^
  --optim Muon ^
  --epochs 5 ^
  --stage2-epochs 20 ^
  --bsz 32 ^
  --eval-bsz 64 ^
  --lr-backbone 1e-6 ^
  --lr-classifier 1e-3 ^
  --stage2-lr 1e-3 ^
  --wd 1e-2 ^
  --shots 16 ^
  --loss-name BalancedSoftmax ^
  --no-cutmix

if errorlevel 1 goto :error

echo.
echo =====================================================================
echo [SWAT] SUCCESS: All 8 COCO RQ1 experiments completed!
echo =====================================================================
exit /b 0

:error
echo.
echo =====================================================================
echo [SWAT] ERROR: Script failed with error code %errorlevel%
echo =====================================================================
exit /b %errorlevel%
