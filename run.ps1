param([string]$Data = 'AI_sample_CAD', [string]$Output = 'results/local')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) { throw 'Run setup.ps1 first.' }
& $python inspect_parts.py --dir $Data --out (Join-Path $Output 'case1')
if ($LASTEXITCODE -ne 0) { throw 'Inspection failed.' }
$case2 = Join-Path $Data 'TestCase2'
if (Test-Path $case2) {
    & $python inspect_parts.py --dir $case2 --out (Join-Path $Output 'testcase2')
    if ($LASTEXITCODE -ne 0) { throw 'Test Case 2 inspection failed.' }
} else {
    Write-Warning 'Test Case 2 inputs are missing. Add the original TestCase2 folder under AI_sample_CAD and rerun.'
}
