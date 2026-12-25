$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".tools/mlflow-runtime/Scripts/python.exe"
$db = (Join-Path $repo ".tools/mlflow/tracking.db").Replace("\", "/")
if (!(Test-Path $python) -or !(Test-Path $db)) {
    throw "Set up the local tracking environment and import runs first (docs/mlflow.md)."
}
$env:MLFLOW_ENABLE_TELEMETRY = "false"
$env:HF_HUB_OFFLINE = "1"
$env:PATH = "$(Split-Path -Parent $python);$env:PATH"
& $python -B -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri "sqlite:///$db" --no-serve-artifacts
exit $LASTEXITCODE
