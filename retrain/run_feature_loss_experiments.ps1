# Resumable CycleGAN feature-loss training, translation, export, and pad-train 2.1.0 evaluation.
# Logs every executed PowerShell command verbatim to retrain\executed_commands.txt and full
# console output per step to results\logs\<step>.log.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File retrain\run_feature_loss_experiments.ps1
#   powershell -ExecutionPolicy Bypass -File retrain\run_feature_loss_experiments.ps1 -Datasets IDIAP
#   powershell -ExecutionPolicy Bypass -File retrain\run_feature_loss_experiments.ps1 -DryRun
param(
    [string[]]$Datasets = @("IDIAP", "PLUS", "SCUT"),
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Datasets = @($Datasets | ForEach-Object { $_ -split "," } | Where-Object { $_ } | ForEach-Object { $_.ToUpperInvariant() })

$REPO = Split-Path -Parent $PSScriptRoot
$RETRAIN = $PSScriptRoot
$CYC = Join-Path $RETRAIN "pytorch-CycleGAN-and-pix2pix"
$TOOLS = Join-Path $REPO "tools"
$RESULTS = Join-Path $REPO "results"
$LOG_DIR = Join-Path $RESULTS "logs"
$CMD_LOG = Join-Path $RETRAIN "executed_commands.txt"

$VenvPy = Join-Path (Split-Path -Parent $REPO) ".venv\Scripts\python.exe"
$PY = if (Test-Path $VenvPy) { $VenvPy } else { "python" }
$DATA_ROOT = if ($env:PAD_DATA_ROOT) { $env:PAD_DATA_ROOT } else { Join-Path (Split-Path -Parent $REPO) "data" }
$WORKERS = [Environment]::ProcessorCount

New-Item -ItemType Directory -Force $LOG_DIR | Out-Null

function Invoke-Logged {
    param(
        [string]$StepName,
        [string]$Cwd,
        [string]$Exe,
        [string[]]$ArgList
    )
    $cmdText = "$Exe " + ($ArgList -join " ")
    if ($DryRun) {
        Write-Host "[DRYRUN] [$StepName] [CWD=$Cwd] $cmdText"
        return 0
    }

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $CMD_LOG -Value "[$ts] [$StepName] [CWD=$Cwd] $cmdText" -Encoding UTF8

    $stepLog = Join-Path $LOG_DIR "$StepName.log"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $code = 0
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    Push-Location $Cwd
    try {
        & $Exe -u -X utf8 @ArgList 2>&1 | ForEach-Object {
            $line = "$_"
            Add-Content -Path $stepLog -Value $line -Encoding UTF8
            Write-Host $line
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEAP
        Pop-Location
    }
    $sw.Stop()
    $secs = [int][Math]::Round($sw.Elapsed.TotalSeconds)
    $tsEnd = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $CMD_LOG -Value "[$tsEnd] [$StepName] exit=$code (${secs}s)" -Encoding UTF8
    if ($code -ne 0) {
        throw "Step '$StepName' failed with exit code $code (see $stepLog)"
    }
    return $code
}

$CONFIGS = @{
    "IDIAP" = @{
        ds_dir         = "idiap_fv"
        run_name       = "idiap_fsc_feat3"
        source_name    = "CycleGAN-fsc-feat3-IDIAP"
        syn_dir        = "IDIAP"
        n_epochs       = 30
        n_epochs_decay = 30
        csv            = Join-Path $RESULTS "results_pad_train_v210_IDIAP_cyclegan_feat3.csv"
    }
    "PLUS" = @{
        ds_dir         = "plus_fv"
        run_name       = "plus_fsc_feat3"
        source_name    = "CycleGAN-fsc-feat3-PLUS"
        syn_dir        = "PLUS_matched"
        n_epochs       = 30
        n_epochs_decay = 30
        csv            = Join-Path $RESULTS "results_pad_train_v210_PLUS_cyclegan_feat3.csv"
    }
    "SCUT" = @{
        ds_dir         = "scut_fv"
        run_name       = "scut_fsc_feat3"
        source_name    = "CycleGAN-fsc-feat3-SCUT"
        syn_dir        = "SCUT"
        n_epochs       = 15
        n_epochs_decay = 15
        csv            = Join-Path $RESULTS "results_pad_train_v210_SCUT_cyclegan_feat3.csv"
    }
}

foreach ($ds in $Datasets) {
    if (-not $CONFIGS.ContainsKey($ds)) {
        throw "Unknown dataset '$ds'. Supported: IDIAP, PLUS, SCUT"
    }
    $cfg = $CONFIGS[$ds]
    $dataroot = "../datasets/$($cfg.ds_dir)"
    $runName = $cfg.run_name
    $totalEpochs = $cfg.n_epochs + $cfg.n_epochs_decay
    $ckptDir = Join-Path $CYC "checkpoints\$runName"
    $finalWeight = Join-Path $ckptDir "${totalEpochs}_net_G_A.pth"

    Write-Host "=== [$ds] Training ($runName, $totalEpochs epochs) ==="
    if (Test-Path $finalWeight) {
        Write-Host "Skipping train: found $finalWeight"
    } else {
        if (-not $DryRun) {
            New-Item -ItemType Directory -Force $ckptDir | Out-Null
        }
        $trainArgs = @(
            "train.py",
            "--dataroot", $dataroot,
            "--name", $runName,
            "--model", "cycle_gan",
            "--netG", "resnet_9blocks_fsc_noise",
            "--netD", "basic_fsc",
            "--input_nc", "1",
            "--output_nc", "1",
            "--preprocess", "pad4",
            "--no_flip",
            "--preload_ram",
            "--batch_size", "4",
            "--num_threads", "0",
            "--amp",
            "--no_html",
            "--n_epochs", "$($cfg.n_epochs)",
            "--n_epochs_decay", "$($cfg.n_epochs_decay)",
            "--save_epoch_freq", "5",
            "--lambda_spec", "0.5",
            "--lambda_fourier", "1.0",
            "--lambda_lbp", "2.5",
            "--lambda_haralick", "0.5",
            "--lbp_tau", "0.35",
            "--feat_match", "moments",
            "--feat_direction", "AtoB"
        )
        [void](Invoke-Logged -StepName "${ds}_train" -Cwd $CYC -Exe $PY -ArgList $trainArgs)
    }

    $testImgDir = Join-Path $CYC "results\$runName\test_latest\images"
    $testAFolder = Join-Path $RETRAIN "datasets\$($cfg.ds_dir)\testA"
    $expectedTest = [Math]::Min(2048, (Get-ChildItem $testAFolder -File).Count)
    $existingFake = if (Test-Path $testImgDir) { @(Get-ChildItem $testImgDir -Filter "*_fake*.png").Count } else { 0 }

    Write-Host "=== [$ds] Translating testA ($expectedTest images) ==="
    if ($existingFake -ge $expectedTest -and $expectedTest -gt 0) {
        Write-Host "Skipping test: $existingFake images already in $testImgDir"
    } else {
        if (-not $DryRun) {
            New-Item -ItemType Directory -Force $testImgDir | Out-Null
        }
        $testArgs = @(
            "test.py",
            "--dataroot", "$dataroot/testA",
            "--name", $runName,
            "--model", "test",
            "--model_suffix", "_A",
            "--netG", "resnet_9blocks_fsc_noise",
            "--input_nc", "1",
            "--output_nc", "1",
            "--preprocess", "pad4",
            "--no_dropout",
            "--num_test", "2048",
            "--no_flip"
        )
        [void](Invoke-Logged -StepName "${ds}_test" -Cwd $CYC -Exe $PY -ArgList $testArgs)
    }

    $exportRoot = Join-Path $DATA_ROOT $cfg.source_name
    $exportDone = Join-Path $exportRoot ".done"
    Write-Host "=== [$ds] Exporting synthetic samples ($($cfg.source_name)) ==="
    if (Test-Path $exportDone) {
        Write-Host "Skipping export: found $exportDone"
    } else {
        if (-not $DryRun) {
            New-Item -ItemType Directory -Force (Join-Path $exportRoot "$($cfg.syn_dir)\spoof\samples") | Out-Null
        }
        $exportArgs = @(
            "../export_synthetic.py",
            "--results", "results/$runName/test_latest/images",
            "--data-root", $DATA_ROOT,
            "--name", $cfg.source_name,
            "--dataset", $ds,
            "--ref-dir", "$dataroot/testA",
            "--workers", "$WORKERS"
        )
        [void](Invoke-Logged -StepName "${ds}_export" -Cwd $CYC -Exe $PY -ArgList $exportArgs)
        if (-not $DryRun) {
            New-Item -ItemType File -Force $exportDone | Out-Null
        }
    }

    Write-Host "=== [$ds] Evaluating with pad-train ($($cfg.csv)) ==="
    if (Test-Path $cfg.csv) {
        Write-Host "Skipping evaluation: found $($cfg.csv)"
    } else {
        $evalArgs = @(
            "run_pad_train_cleaned.py",
            "--data-root", $DATA_ROOT,
            "--source", $cfg.source_name,
            "--datasets", $ds,
            "--workers", "$WORKERS",
            "--out", $cfg.csv
        )
        [void](Invoke-Logged -StepName "${ds}_eval" -Cwd $TOOLS -Exe $PY -ArgList $evalArgs)
    }
}
