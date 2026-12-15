# Watt’s the Meter? · Notebook guide

**For a project review**, start with v4. Follow one photo from the original archive through the crop and detector to the predicted digit string. The earlier versions document where the training examples and comparison models came from.

## Setup

From the repository root in PowerShell, run

```powershell
uv sync --locked --extra lab
uv run --locked --extra lab jupyter lab
```

Open this folder in JupyterLab or select the project `.venv` Python 3.12 kernel in VS Code. Keep the whole repository together. **Run All on the new numbered walkthroughs** checks the copies against the scripts and displays available aggregate results. The original review and experiment notebooks have their own run instructions. No dataset or GPU is required for source checks. The first three image examples need OpenCV in the kernel or the detector environment.

**To reproduce an experiment**, follow the [v1 source instructions](v1/1-data-preparation/README.md), [review procedure](v1/2-data-cleaning/README.md) and [v2 exports](v2/README.md). For v4 add the Russian register CSV from the [audit](v4/0-data-exploration/meter-photo-audit.ipynb). Set up the [GPU runtimes and starting weights](v1/3-training/README.md) and [PARSeq source, weights and overlay](v3/README.md). Both v4 trainers use the detector environment. Paddle is for the earlier readers. The application download alone does not include training data.

Every notebook has a **Run the stage** section. Change only the chosen command’s switch to `True`, run that cell, then restore `False`. Run one GPU command at a time. Use fresh output folders when repeating a fit and pass the same paths into evaluation. Review the validation results before any test command. Keep photos, IDs, predictions and weights local.

**How to read the code** · Open the outline for source files and function names. `%%part` collects the original Python in order without importing GPU packages or running a script’s main function. The final cell compiles each assembled copy and checks it against disk. Run commands use those original files for correct imports, relative paths and worker processes. Change command arguments in the notebook to vary an experiment. Source cells are checked copies, so editing one does not change training.

## Current workflow · v4

0. [Explore sources and audit meter photos](v4/0-data-exploration/meter-photo-audit.ipynb)

- [v4-01 · Recover the original Dryad crop](v4/1-data-preparation/v4-01.ipynb)
- [v4-02 · Verify geometric matches](v4/1-data-preparation/v4-02.ipynb)
- [v4-03 · Export wider views](v4/1-data-preparation/v4-03.ipynb)
- [v4-04 · Build the two inventories](v4/2-data-cleaning/v4-04.ipynb)
- [v4-05 · Audit before fitting](v4/2-data-cleaning/v4-05.ipynb)
- [v4-06 · Screen training settings](v4/3-training/v4-06.ipynb) → [Run the timed trials](v4/3-training/meter-recipe-trials.ipynb)
- [v4-07 · Train the shared YOLO11n detector](v4/3-training/v4-07.ipynb)
- [v4-08 · Fine-tune PARSeq-Tiny](v4/3-training/v4-08.ipynb)
- [v4-09 · Validate from photo to digits](v4/4-validation/v4-09.ipynb)

## V1 · Electricity and mixed baseline

[Explore the five data sources](v1/0-data-exploration)

- [v1-1 · Prepare electricity photos and readings](v1/1-data-preparation/v1-1.ipynb)
- [v1-2 · Review duplicates and conflicts](v1/2-data-cleaning/v1-2.ipynb)
- [v1-3 · Fit electricity baselines](v1/3-training/v1-3.ipynb)
- [v1-4 · Select electricity checkpoints](v1/4-validation/v1-4.ipynb)
- [v1-5 · Read an electricity photo](v1/5-meter-demo/v1-5.ipynb)

## V2 · Water

- [v2-0 · Inspect Dryad archives](v2/0-data-exploration/v2-0.ipynb)
- [v2-1 · Convert water meter labels](v2/1-data-preparation/v2-1.ipynb)
- [v2-2 · Clean both Dryad tasks](v2/2-data-cleaning/v2-2.ipynb)
- [v2-3 · Train water specialists](v2/3-training/v2-3.ipynb)
- [v2-4 · Evaluate water specialists](v2/4-validation/v2-4.ipynb)
- [v2-5 · Inspect water predictions](v2/5-meter-demo/v2-5.ipynb)

## V3 · Alternative models

[Explore scoring units](v3/0-data-exploration/README.md)

- [v3-1 · Prepare mixed COCO data](v3/1-data-preparation/v3-1.ipynb)
- [v3-2 · Protect held-out reader crops](v3/2-data-cleaning/v3-2.ipynb)
- [v3-3 · Fit RF-DETR and PARSeq](v3/3-training/v3-3.ipynb)
- [v3-4 · Choose a detector per utility](v3/4-validation/v3-4.ipynb)
- [v3-5 · Predict with the selected models](v3/5-meter-demo/v3-5.ipynb)

## Shared benchmark and application

- [compare · Compare checkpoints on shared validation data](validation/compare.ipynb)
- [demo · Trace a reading through the local app](validation/demo.ipynb)
