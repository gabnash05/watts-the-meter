# Reuse the installed CUDA runtime and v3 package overlay.
$ErrorActionPreference = 'Stop'
if ($args.Count -eq 0) { throw 'Usage: run.ps1 <train_detector.py|train_reader.py|evaluate.py|predict.py> [arguments]' }
$scriptName = $args[0]
$modelArgs = @($args | Select-Object -Skip 1)
$commands = @{
    'train_detector.py' = '3-training/train_detector.py'
    'train_reader.py' = '3-training/train_reader.py'
    'evaluate.py' = '4-validation/evaluate.py'
    'predict.py' = '5-meter-demo/predict.py'
}
if ($scriptName -eq 'train.py' -and $modelArgs.Count -gt 0) {
    $scriptName = "train_$($modelArgs[0]).py"
    $modelArgs = @($modelArgs | Select-Object -Skip 1)
}
if (!$commands.ContainsKey($scriptName)) { throw "Unknown v3 command: $scriptName" }
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$local = Join-Path $project '.local-data'
$python = Join-Path $local 'training/detector-env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python runtime missing: $python" }
$runtime = @{
    PYTHONUTF8 = '1'
    TORCH_DEVICE_BACKEND_AUTOLOAD = '0'
    PYTHONPATH = Join-Path $local 'v3/vendor'
    RF_HOME = Join-Path $local 'v3/rf-weights'
    MPLCONFIGDIR = Join-Path $local 'v3/matplotlib'
    YOLO_CONFIG_DIR = Join-Path $local 'v3/ultralytics'
}
New-Item -ItemType Directory -Path $runtime.YOLO_CONFIG_DIR -Force | Out-Null
$previous = @{}
Push-Location $project
try {
    foreach ($name in $runtime.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $runtime[$name], 'Process')
    }
    & $python -u -B (Join-Path $PSScriptRoot $commands[$scriptName]) @modelArgs
    exit $LASTEXITCODE
} finally {
    foreach ($name in $previous.Keys) {
        if ($null -eq $previous[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }
    Pop-Location
}
