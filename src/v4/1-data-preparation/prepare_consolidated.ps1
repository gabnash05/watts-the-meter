param([switch]$RematchDryad)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$cvPython = Join-Path $project '.local-data/training/detector-env/Scripts/python.exe'
$python = Join-Path $project '.venv/Scripts/python.exe'
$cleaning = Join-Path $project 'src/v4/2-data-cleaning'
$evidence = Join-Path $project '.local-data/v4/dryad-pairs'

function Invoke-Stage([string]$Runtime, [string]$Script) {
    Write-Host (Split-Path -Leaf $Script)
    & $Runtime -Bu $Script
    if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed in $Script" }
}

$needsEvidence = !(Test-Path -LiteralPath (Join-Path $evidence 'pixel-evidence.jsonl')) -or
                 !(Test-Path -LiteralPath (Join-Path $evidence 'matches.jsonl'))
if ($RematchDryad -or $needsEvidence) {
    Invoke-Stage $cvPython (Join-Path $PSScriptRoot 'step_01_replay_dryad.py')
    Invoke-Stage $cvPython (Join-Path $PSScriptRoot 'step_02_align_dryad.py')
} else {
    Write-Host 'Reusing the existing full-archive Dryad match evidence.'
}
Invoke-Stage $cvPython (Join-Path $PSScriptRoot 'step_03_export_wider_crops.py')
Invoke-Stage $python (Join-Path $cleaning 'step_04_consolidate.py')
Invoke-Stage $python (Join-Path $cleaning 'step_05_validate.py')
