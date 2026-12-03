param(
    [string]$Manifest = 'data/manifest.json',
    [string]$ImageRoot = 'data/raw/Snapshot_WI-Oh_Deer_Photos/Deer',
    [string]$Output = 'outputs/final',
    [ValidateSet('all','prepare','train','development','test')]
    [string]$Stage = 'all',
    [ValidateRange(1,8)]
    [int]$Workers = 4
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $taskPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $taskPython)) {
        throw 'Create .venv and install requirements.txt first; see README.md.'
    }
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OHDEER_INFERENCE_WORKERS = [string]$Workers
    & $taskPython -m ohdeer.final_protocol --manifest $Manifest --image-root $ImageRoot --history configs/midterm_evaluation_history.json --config configs/kaggle_final.json --output $Output --stage $Stage
    if ($LASTEXITCODE -ne 0) { throw 'Final experiment failed. Check the error before resuming.' }
}
finally { Pop-Location }
