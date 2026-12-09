$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed. Install Python 3.11 or newer.' }
}
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check internet access and rerun setup.ps1.' }
& ./.venv/Scripts/python.exe -c "import cv2, numpy, torch; from transformers import AutoModel; print('Dependencies ready. Downloading DINOv2...'); AutoModel.from_pretrained('facebook/dinov2-base'); print('Setup complete.')"
if ($LASTEXITCODE -ne 0) { throw 'Model setup failed. Check internet access and rerun setup.ps1.' }
