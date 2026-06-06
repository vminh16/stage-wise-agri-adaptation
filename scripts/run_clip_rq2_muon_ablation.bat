@echo off
setlocal

cd /d "%~dp0.."

set "PYTHON_EXE=%USERPROFILE%\anaconda3\envs\swat\python.exe"
if not exist "%PYTHON_EXE%" (
    echo swat python.exe not found at "%PYTHON_EXE%"
    exit /b 1
)

set "SEEDS=42 43 44 45 46"
set "EPOCHS=5"
set "STAGE2_EPOCHS=10"
set "BATCH_SIZE=16"
set "SUFFIX=5seed"

if /I "%~1"=="smoke" (
    set "SEEDS=42"
    set "EPOCHS=1"
    set "STAGE2_EPOCHS=1"
    set "BATCH_SIZE=8"
    set "SUFFIX=smoke"
)

set "COMMON=experiments\run_multi_seeds.py --script experiments\clip_baseline_2stage.py --metric-schema clip_rq2 --checkpoint-policy none --seeds %SEEDS% --epochs %EPOCHS% --stage2-epochs %STAGE2_EPOCHS% --bsz %BATCH_SIZE% --optim Muon --lr-backbone 1e-6 --lr-classifier 1e-4 --wd 1e-2 --shots 16"

if /I "%~1"=="dryrun" (
    echo Python: "%PYTHON_EXE%"
    echo Common args: %COMMON%
    echo Reference output: artifacts\results\rq2_clip_muon_full_%SUFFIX%
    echo Ablation outputs: artifacts\results\rq2_clip_muon_no_cutmix_%SUFFIX%, artifacts\results\rq2_clip_muon_ce_%SUFFIX%, artifacts\results\rq2_clip_muon_no_wiseft_%SUFFIX%, artifacts\results\rq2_clip_muon_no_tau_%SUFFIX%
    echo Dry run completed. No training was started.
    exit /b 0
)

echo Running RQ2 CLIP Muon reference: full recipe
"%PYTHON_EXE%" %COMMON% --output-dir artifacts\results\rq2_clip_muon_full_%SUFFIX% --loss-name BalancedSoftmax --cutmix true
if errorlevel 1 exit /b 1

echo Running RQ2 CLIP Muon ablation: no CutMix
"%PYTHON_EXE%" %COMMON% --output-dir artifacts\results\rq2_clip_muon_no_cutmix_%SUFFIX% --loss-name BalancedSoftmax --cutmix false
if errorlevel 1 exit /b 1

echo Running RQ2 CLIP Muon ablation: CE loss
"%PYTHON_EXE%" %COMMON% --output-dir artifacts\results\rq2_clip_muon_ce_%SUFFIX% --loss-name CE --cutmix true
if errorlevel 1 exit /b 1

echo Running RQ2 CLIP Muon ablation: no WiSE-FT
"%PYTHON_EXE%" %COMMON% --output-dir artifacts\results\rq2_clip_muon_no_wiseft_%SUFFIX% --loss-name BalancedSoftmax --cutmix true --no-wsft
if errorlevel 1 exit /b 1

echo Running RQ2 CLIP Muon ablation: no Tau
"%PYTHON_EXE%" %COMMON% --output-dir artifacts\results\rq2_clip_muon_no_tau_%SUFFIX% --loss-name BalancedSoftmax --cutmix true --no-tau
if errorlevel 1 exit /b 1

echo RQ2 CLIP Muon ablations completed.
