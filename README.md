# CAD inspection

Compare a CAD render with a real photograph to identify present and missing assembly parts. The pipeline uses the supplied stencil mask and JSON part names, frozen DINOv2 features, CAD-to-photo registration and local part matching.

## Run on Windows

Use Python 3.11 or newer. Open PowerShell in this repository:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Setup creates a local virtual environment, installs dependencies and downloads `facebook/dinov2-base`. Internet access is required for initial setup. Inference uses CUDA when available, otherwise CPU.

## Input files

Supply the original assignment data locally; images and generated reports are not included in this repository.

```text
AI_sample_CAD/
  FG_00.png
  Mask_00_00.bmp
  0000.json
  BG_00.png
  BG_00_TestImage.png
  BG_00_TestImage2.png
  BG_00_TestImage3.png
  TestCase2/
    FG_00.png
    Mask_00_00.bmp
    0000.json
    BG_00.png
```

The launcher processes both cases when available. Missing Test Case 2 inputs produce a warning.

For custom data:

```powershell
.\.venv\Scripts\python.exe inspect_parts.py --real photo.png --cad cad.png --mask mask.bmp --json parts.json --out results/custom
```

## Output

Each image produces a PNG overlay and JSON/CSV reports. Green indicates present parts; red marks absent parts at their expected locations. Hidden or insufficiently visible parts remain not verifiable. Reports retain original JSON names, confidence scores and review flags.

Default results are written to `results/local/case1` and `results/local/testcase2`.

## Project structure

- `inspect_parts.py`: command-line interface.
- `cad_inspect/core.py`: data loading, registration, features and presence decisions.
- `cad_inspect/report.py`: annotated output and structured reports.
- `tests/eval_sample_data.py`: evaluation against the supplied manual labels.
- `tests/edge_cases.py`: synthetic stress cases.
- `ARCHITECTURE.md`: proposed position, dimension and orientation validation.

Run the evaluation after providing both test cases:

```powershell
.\.venv\Scripts\python.exe tests/eval_sample_data.py
.\.venv\Scripts\python.exe tests/edge_cases.py
```

## Scope

Presence detection is implemented. Physical dimension and position validation are a proposed extension. Confidence scores are heuristic, and repeated-part comparison can fail when all similar instances are missing. A planar homography cannot fully model depth-dependent viewpoint changes.
