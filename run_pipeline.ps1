# End-to-end reproduction. Every step is resumable; re-running skips completed measurements.
# Usage (from the project folder):  powershell -ExecutionPolicy Bypass -File .\run_pipeline.ps1 [-From tuning]
param([ValidateSet("setup", "tuning", "main")] [string]$From = "setup")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
. .\env.ps1
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\logs | Out-Null

function Step($name, [string[]]$cmd) {
    Write-Host "`n==== $name ====" -ForegroundColor Cyan
    $log = "results\logs\$name.log"
    Set-Content -Path $log -Value "" -Encoding utf8
    # Windows PowerShell 5.1 turns native stderr lines into errors; judge success by exit code only.
    $ErrorActionPreference = "Continue"
    & $py -u @cmd *>&1 | ForEach-Object { $line = "$_"; Write-Host $line; Add-Content -Path $log -Value $line -Encoding utf8 }
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "$name failed (exit $code)" }
}

if ($From -eq "setup") {
    docker compose up -d --wait
    Step "setup_database" @("scripts\setup_database.py")
    Step "load_data" @("scripts\load_data.py")
    Step "build_indexes" @("scripts\build_indexes.py")
    Step "capture_environment" @("scripts\capture_environment.py")
    Step "smoke" @("scripts\run_benchmark.py", "--phase", "smoke")
}
if ($From -in @("setup", "tuning")) {
    Step "tuning" @("scripts\run_benchmark.py", "--phase", "tuning")
    Step "select_ann_config" @("scripts\select_ann_config.py")
}
Step "main" @("scripts\run_benchmark.py", "--phase", "main")
Step "defaults" @("scripts\run_benchmark.py", "--phase", "defaults")
Step "validate_ground_truth" @("scripts\validate_ground_truth.py")
Step "summary_main" @("scripts\summarize_runs.py", "--phase", "main")
Step "train_selector" @("scripts\train_selector.py")
Step "evaluate_selector" @("scripts\evaluate_selector.py", "--live")
Step "generate_figures" @("scripts\generate_figures.py")
Write-Host "`nPipeline complete." -ForegroundColor Green
