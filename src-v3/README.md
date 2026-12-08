# Watt's the Meter? v3

V3 uses PARSeq-Tiny to transcribe digits from an original-resolution register crop. It evaluates RF-DETR Nano against two existing YOLO11n detectors. The [local showcase](../showcase/README.md) uses the validation-selected YOLO11n presets with PARSeq-Tiny. Choose the detector for your meter utility in Settings.

## Runtime and local inputs

Use Python 3.12 and the CUDA detector environment from the [v1 GPU setup](../src-v1/3-training/README.md#set-up-the-gpu-runtimes). The verified environment uses Torch 2.7.1+cu118 and torchvision 0.22.1+cu118. The v3 launcher adds the existing ignored package overlay at `.local-data/v3/vendor`. Keep model-dependent GPU commands sequential on the 4 GiB laptop GPU. If the overlay is missing, rebuild it beside the existing CUDA environment:

```powershell
uv pip install --python .local-data/training/detector-env/Scripts/python.exe --target .local-data/v3/vendor --no-deps -r src-v3/requirements.txt
```

The pretrained RF-DETR Nano checkpoint goes at `.local-data/v3/rf-weights/rf-detr-nano.pth`. The stock reader goes at `.local-data/v3/torch-hub/checkpoints/parseq_tiny-e7a21b54.pt`. Use PARSeq source revision `1902db043c029a7e03a3818c616c06600af574be` at `.local-data/v3/parseq-main`, including its `configs` directory. The local archive SHA-256 is `7015d3c8f876fc1a1437f544300aec1247c6f3b44383e650a1d55ef4a0d4c4ea`. The pretrained filenames refer to upstream RF-DETR and PARSeq release assets. Training takes explicit local weights and can run offline once the environment and model files are installed.

Build the reviewed v1 exports using the [v1 preparation](../src-v1/1-data-preparation/README.md) and [cleaning steps](../src-v1/2-data-cleaning/README.md) when they are missing. Reuse the same local reviewed decision file to reproduce the electricity split. Run the [v2 preparation and cleaning commands](../src-v2/README.md#run-in-order) to reproduce the Dryad manifests. The default YOLO paths come from the v1 mixed localization and v2 Dryad training runs.

## Follow the six stages

1. [Data exploration](0-data-exploration/README.md) identifies sources, labels and scoring units.
2. [Detector preparation](1-data-preparation/prepare_detector.py) builds mixed COCO splits from reviewed exports.
3. [Reader cleaning](2-data-cleaning/clean_reader.py) checks digit strings and excludes duplicate training pixels after reserving held-out crops.
4. [Training](3-training/) contains separate RF-DETR and PARSeq experiments. The YOLO comparators reuse existing v1 and v2 checkpoints.
5. [Validation](4-validation/) compares detectors by utility and measures reader exact match.
6. [Meter demo](5-meter-demo/predict.py) maps a detected box to a full-resolution crop and proposes digits for confirmation.

The mixed detector uses up to 448 unique Dryad train photos alongside the eligible electricity photos. Reader training uses all eligible Dryad crops and draws each electricity crop 12 times per epoch. Held-out splits follow the audited inputs. Meter identities are unavailable for many records. Keep the reviewed group decisions and treat the remaining split independence as provisional. The preparation report records manifest hashes and counts.

## Prepare and train

From the project root:

```powershell
& .venv/Scripts/python.exe -B src-v3/1-data-preparation/prepare_detector.py
& ./src-v3/run.ps1 train_detector.py --output .local-data/v3/detector-short
```

The detector uses one epoch at 384 px with a frozen encoder, batch 4, and four accumulation steps. A matching run with a valid `last.ckpt` can continue with a larger `--epochs` target. Use a fresh output directory for changed inputs or a failed run without a checkpoint. If batch 4 exhausts VRAM, retry at batch 2 in a fresh directory. Use the best checkpoint from the short run for validation.

The one-epoch reader is at `.local-data/v3/reader-short/best.pt`. Rebuild it only when needed:

```powershell
& ./src-v3/run.ps1 train_reader.py --output .local-data/v3/reader-rebuild
```

## Evaluate and predict

```powershell
& ./src-v3/run.ps1 evaluate.py test --reader-only --device cpu --output .local-data/v3/reports/reader-recheck
& ./src-v3/run.ps1 evaluate.py valid --rf .local-data/v3/detector-short/checkpoint_best_total.pth --output .local-data/v3/reports/valid
& ./src-v3/run.ps1 evaluate.py test --selection .local-data/v3/reports/valid/selection.json --output .local-data/v3/reports/test
& ./src-v3/run.ps1 predict.py meter-photo.jpg --utility electricity --selection .local-data/v3/reports/valid/selection.json --output .local-data/v3/demo/example
```

Add `--reader PATH` to score or use an alternate reader checkpoint. Omit `--rf` if the RF-DETR run produces no usable checkpoint. Pass `--device cpu` to compare or predict with CPU inference. Each command takes a fresh output directory. Validation picks a detector per utility and records checkpoint fingerprints. Test uses that saved choice.

Electricity exact match compares whole digit strings and keeps leading zeros. Manual crops isolate recognition errors. The optional historical YOLO crops reproduce the earlier reader experiment. The live comparison reports coverage of the reference reading window, overlap, and candidate latency. Labeled decimal positions are unavailable in the digit-only benchmark. Rolling cases are saved individually.

Dryad localization uses 300 validation and 500 test images sampled deterministically. Validation excludes photos used by the older mixed YOLO run. Recognition scores all cleaned validation and test crops in batches of eight and reports results separately by wheel count. Phone-photo predictions process one image at a time. The publisher provides separate detection and recognition inventories. The v3 benchmark evaluates them separately. The report includes individual predictions and local crop examples. The single-photo command returns a box in normalized-orientation image pixels, a cropped image when available, and a digit suggestion or retake/manual-entry state.
