# Optional preparation before wearing the headset; the same action exists in VR.
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$python = Join-Path $projectRoot 'runtime/python/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $projectRoot '.venv/Scripts/python.exe' }
Push-Location -LiteralPath $projectRoot
try {
    & $python -X utf8 -c 'from streetlab.quest_voice import install; install(); print("Voice ready")'
    if ($LASTEXITCODE -ne 0) { throw 'Voice setup failed. Check the network and package availability.' }
} finally {
    Pop-Location
}
