param(
    [int[]]$Seeds = @(42, 43, 44, 45, 46),
    [int]$Epochs = 10,
    [int]$Stage2Epochs = 20,
    [int]$BatchSize = 32,
    [int]$EvalBatchSize = 64,
    [int]$NumWorkers = 2,
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if ($Smoke) {
    $Seeds = @(42)
    $Epochs = 1
    $Stage2Epochs = 1
    $BatchSize = 8
    $EvalBatchSize = 16
    $NumWorkers = 0
}

$PythonExe = Join-Path $env:USERPROFILE "anaconda3\envs\swat\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "swat python.exe not found at $PythonExe"
}

$SeedArgs = $Seeds | ForEach-Object { [string]$_ }
$CommonArgs = @(
    "experiments/run_multi_seeds.py",
    "--script", "experiments/resnet50_baseline_2stage.py",
    "--metric-schema", "resnet50",
    "--checkpoint-policy", "none",
    "--seeds"
) + $SeedArgs + @(
    "--epochs", [string]$Epochs,
    "--stage2-epochs", [string]$Stage2Epochs,
    "--bsz", [string]$BatchSize,
    "--eval-bsz", [string]$EvalBatchSize,
    "--num-workers", [string]$NumWorkers,
    "--lr-backbone", "1e-5",
    "--lr-classifier", "1e-3",
    "--stage2-lr", "1e-3",
    "--wd", "1e-2",
    "--shots", "16",
    "--loss-name", "BalancedSoftmax",
    "--max-source-side", "2048",
    "--no-cutmix"
)

$RunSuffix = "$($Seeds.Count)seed"
if ($Smoke) {
    $RunSuffix = "smoke"
}

& $PythonExe @CommonArgs `
    "--output-dir" "artifacts/results/paper_v1_resnet50_adamw_$RunSuffix" `
    "--optim" "AdamW"

& $PythonExe @CommonArgs `
    "--output-dir" "artifacts/results/paper_v1_resnet50_muon_$RunSuffix" `
    "--optim" "Muon"
