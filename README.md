# Watt's the Meter?

A CSC173 intelligent systems project that reads a household utility meter from a phone photo. The user checks the predicted digits against the photographed display. Later, dated, verified readings and applicable rates will support usage tracking and an estimate of the bill at the end of the billing cycle.

The first deliverable is a fine-tuned vision model evaluated on full photos, with electricity meters as the primary use case. The [product requirements and model plan](docs/PRD.md) describe the experiments, candidate datasets, diagrams and agreed evaluation criteria.

## Run the application

[View the final project](https://gabnash05.github.io/nasayao-csc173-repository/final-project/) and [download the matching source, model weights and checksums](https://github.com/gabnash05/nasayao-csc173-repository/releases/tag/watts-v4). Extract both archives into one folder. Follow the [showcase installation instructions](showcase/README.md) for Windows, Linux, or macOS on Apple silicon. The Linux and macOS launchers are `bash showcase/setup.sh` and `bash showcase/start.sh`. Windows uses `.\showcase\start.ps1` after runtime setup.

## Local Python setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.12. From the repository root, run these PowerShell commands to keep the environment and package cache on the project drive.

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.local-data/uv-cache'
uv sync --locked
```

In VS Code, select the project's `.venv/Scripts/python.exe` as the interpreter and notebook kernel. From a terminal, use `uv run python` to run scripts. For JupyterLab, run `uv sync --locked --extra lab` and then `uv run --locked --extra lab jupyter lab`.

## Electricity and water model workflow (v3)

[Prepare, train, evaluate, and run v3](src-v3/README.md) with PARSeq-Tiny and the locally selected register detector.

[Prepare the v4 combined dataset and screen training recipes](src-v4/README.md) for the shared detector and wider-crop reader.

## Dryad-only detector and reader (v2)

[Run the Dryad detection and reading workflow](src-v2/README.md) to fine-tune YOLO11n for register localization and PP-OCRv5 for digit recognition.

## Original electricity workflow (v1)

0. Explore the source datasets in the notebooks below.
1. [Prepare the localization and digit-reading datasets](src-v1/1-data-preparation/README.md).
2. [Audit and review the prepared datasets](src-v1/2-data-cleaning/README.md).
3. [Train the detector and digit reader](src-v1/3-training/README.md).
4. [Review validation and held-out tests](src-v1/4-validation/README.md).
5. [Try the meter reader with your own photos](src-v1/5-meter-demo/README.md).

## Dataset exploration

Run these notebooks with the project's Python environment. Each reads the local ZIP directly.

| Notebook | Data folder |
|---|---|
| [Dryad word-wheel water meters](src-v1/0-data-exploration/dryad-word-wheel-exploration.ipynb) | `.local-data/dryad/` |
| [YUVA EB electricity meters](src-v1/0-data-exploration/yuva-eb-exploration.ipynb) | `.local-data/yuva-eb/` |
| [SIPL electricity meters](src-v1/0-data-exploration/sipl-electricity-meter-exploration.ipynb) | `.local-data/sipl/` |
| [EMR electricity meters](src-v1/0-data-exploration/emr-exploration.ipynb) | `.local-data/emr/` |
| [WattWise meter exports](src-v1/0-data-exploration/wattwise-exploration.ipynb) | `.local-data/wattwise/` |
