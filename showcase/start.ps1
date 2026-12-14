param([int]$Port = 8765, [string]$Bind = '127.0.0.1', [string]$Cert, [string]$Key)
$ErrorActionPreference = 'Stop'
if ([bool]$Cert -ne [bool]$Key) { throw 'Provide both -Cert and -Key.' }
$tls = @()
if ($Cert) { $tls = @('--cert', (Resolve-Path -LiteralPath $Cert).Path, '--key', (Resolve-Path -LiteralPath $Key).Path) }
Push-Location $PSScriptRoot
try {
    $lock = (Get-FileHash 'package-lock.json').Hash
    $stamp = 'node_modules/.showcase-lock'
    if (!(Test-Path 'node_modules/.bin/vite.cmd') -or !(Test-Path $stamp) -or
        (Get-Content $stamp -Raw).Trim() -ne $lock) {
        npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE) { throw 'Frontend setup failed.' }
        Set-Content -LiteralPath $stamp -Value $lock
    }
    npm.cmd run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
    $library = New-Item -Force -ItemType Directory -Path '../.local-data/models'
    foreach ($item in @(@('v1','training/runs'), @('v2','dryad-v2/runs'), @('v1-initial','training/initial-reader-run'))) {
        $target = Join-Path '../.local-data' $item[1]
        $alias = Join-Path $library.FullName $item[0]
        if ((Test-Path $target) -and !(Test-Path $alias)) {
            New-Item -ItemType Junction -Path $alias -Target (Resolve-Path $target).Path | Out-Null
        }
    }
    & '../.venv/Scripts/python.exe' -B server.py --bind $Bind --port $Port @tls
    exit $LASTEXITCODE
} finally { Pop-Location }
