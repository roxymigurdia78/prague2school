$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$application = Join-Path $projectRoot 'prague.exe'
if (Test-Path -LiteralPath $application -PathType Leaf) {
    Start-Process -FilePath $application -WorkingDirectory $projectRoot -WindowStyle Normal
} else {
    $python = Join-Path $projectRoot 'runtime/python/pythonw.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { $python = Join-Path $projectRoot '.venv/Scripts/pythonw.exe' }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { $python = (Get-Command pythonw).Source }
    Start-Process -FilePath $python -ArgumentList @('-X', 'utf8', 'run.py', 'desktop') -WorkingDirectory $projectRoot -WindowStyle Normal
}
