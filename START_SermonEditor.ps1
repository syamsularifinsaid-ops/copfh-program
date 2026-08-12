param(
    [string]$ProjectOrVideo
)

Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH = "$PSScriptRoot\src;" + $env:PYTHONPATH
$saePython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $saePython -PathType Leaf)) {
    $saePython = "python"
}

& $saePython -m sermon_editor.cli doctor
if ($LASTEXITCODE -ge 2) {
    Write-Error "GPU/FFmpeg diagnostics are blocked."
    exit 2
}

if ([string]::IsNullOrWhiteSpace($ProjectOrVideo)) {
    & $saePython -m sermon_editor.cli gui
} else {
    & $saePython -m sermon_editor.cli gui $ProjectOrVideo
}
exit $LASTEXITCODE
