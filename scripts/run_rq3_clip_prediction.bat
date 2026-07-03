@echo off
setlocal

cd /d "%~dp0.."

set "PYTHON_EXE=C:\Users\USER\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PYTHON_EXE%" (
    echo swat python.exe not found at "%PYTHON_EXE%", falling back to "python"
    set "PYTHON_EXE=python"
)

set "SEEDS=42"
set "EPOCHS=5"
set "STAGE2_EPOCHS=10"
set "BATCH_SIZE=16"
set "SUFFIX=seed42"

if /I "%~1"=="smoke" (
    set "EPOCHS=1"
    set "STAGE2_EPOCHS=1"
    set "BATCH_SIZE=8"
    set "SUFFIX=smoke"
)

set "OUTPUT_DIR=artifacts\results\imagewoof_rq3_clip_muon_full_%SUFFIX%"
set "SEED_DIR=%OUTPUT_DIR%\seed_42"
set "ANALYSIS_DIR=%SEED_DIR%\rq3_analysis"
set "COMMON=experiments\run_multi_seeds.py --script experiments\clip_baseline_2stage.py --metric-schema clip_rq2 --checkpoint-policy stage2 --seeds %SEEDS% --output-dir %OUTPUT_DIR% --epochs %EPOCHS% --stage2-epochs %STAGE2_EPOCHS% --bsz %BATCH_SIZE% --optim Muon --lr-backbone 1e-6 --lr-classifier 1e-4 --wd 1e-2 --shots 16 --loss-name BalancedSoftmax --cutmix true --save-predictions --top-k 3 --root data\imagewoof_subset --train-csv data\imagewoof_subset\splits\train.csv --val-csv data\imagewoof_subset\splits\val.csv --test-csv data\imagewoof_subset\splits\test.csv --split-metadata data\imagewoof_subset\splits\split_metadata.json"
set "ANALYZE=experiments\rq3_prediction_analysis.py --predictions-csv %SEED_DIR%\predictions_test.csv --metrics-json %SEED_DIR%\metrics.json --output-dir %ANALYSIS_DIR% --run-name rq3_clip_muon_full_%SUFFIX% --num-bins 10"

if /I "%~1"=="dryrun" (
    echo Python: "%PYTHON_EXE%"
    echo Train command:
    echo "%PYTHON_EXE%" %COMMON%
    echo Analysis command:
    echo "%PYTHON_EXE%" %ANALYZE%
    echo Output directory: %OUTPUT_DIR%
    echo Dry run completed. No training was started.
    exit /b 0
)

echo Running RQ3 CLIP Muon practical prediction train/export phase
"%PYTHON_EXE%" %COMMON%
if errorlevel 1 exit /b 1

echo Running RQ3 prediction artifact analysis
"%PYTHON_EXE%" %ANALYZE%
if errorlevel 1 exit /b 1

echo RQ3 CLIP prediction artifacts completed: %ANALYSIS_DIR%
