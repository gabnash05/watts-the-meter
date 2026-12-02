# Dryad water-meter detector and reader

V2 fine-tunes **YOLO11n** to find the digit register and **English PP-OCRv5 mobile** to read it. Both use Dryad data only. The detector learns from boxes derived from segmentation masks. The reader learns from the publisher’s five- and six-wheel crops and transcriptions. The demo applies both models to a full photo and shows the crop for confirmation.

## Run in order

From the repository root, use the project Python for data preparation. Reuse the pinned PyTorch and PaddleOCR environments, source, and pretrained weights from the [v1 GPU setup](../src-v1/3-training/README.md#set-up-the-gpu-runtimes). Keep the GPU commands sequential on the 4 GiB laptop GPU.

```powershell
$project = '.\.venv\Scripts\python.exe'
$detector = '.\.local-data\training\detector-env\Scripts\python.exe'
$reader = '.\.local-data\training\reader-env\Scripts\python.exe'

& $project src-v2/0-data-exploration/explore_dryad.py
& $project src-v2/1-data-preparation/prepare_localization.py
& $project src-v2/1-data-preparation/prepare_reading.py
& $project src-v2/2-data-cleaning/clean_localization.py
& $project src-v2/2-data-cleaning/clean_datasets.py

& $detector src-v2/3-training/train_detector.py smoke
& $reader src-v2/3-training/train_reader.py smoke --batch 4
& $detector src-v2/3-training/train_detector.py train --epochs 50
& $reader src-v2/3-training/train_reader.py train --batch 4 --epochs 30

& $detector src-v2/4-validation/validate_detector.py valid
& $reader src-v2/4-validation/validate_reader.py valid
```

The detector defaults to 512 px, batch 4, and one data-loading worker. Override these with `--imgsz`, `--batch`, and `--workers`. Use the same values for smoke and full training. The detector and reader train on their full cleaned training splits. The small smoke inputs are for checking the runtime and checkpoint export. Full detector validation uses the run's saved image size and batch settings. Reader validation batches up to eight crops and scores every held-out row.

Review validation before opening the official test splits.

```powershell
& $detector src-v2/4-validation/validate_detector.py test
& $reader src-v2/4-validation/validate_reader.py test
```

## Try the notebook demo

Open [the meter demo notebook](5-meter-demo/meter-demo.ipynb) in VS Code with the project `.venv` kernel. Run the first two code cells, click **Upload photo**, then run **Read the photo**. To use the included Dryad image, set `USE_DRYAD_EXAMPLE = True`. You can also set `IMAGE_PATH` to a local photo. The notebook loads the saved detector and validation-selected reader and displays the photo, detected register, crop, and proposed digit string. Use `CROP` for a manual rectangle in the displayed image's pixel coordinates or `ALREADY_CROPPED` for a close-up.

## Notebooks

Use the project `.venv` as the notebook kernel. The scripts create data exports, reports, and weights. The notebooks read those artifacts for inspection.

| Stage | Notebook |
| --- | --- |
| Explore meter images, masks, and labeled crops | [Dryad exploration](0-data-exploration/dryad-word-wheel-exploration.ipynb) |
| Inspect mask-derived boxes and transcriptions | [Preparation review](1-data-preparation/review-preparation.ipynb) |
| Inspect exclusions and split counts | [Cleaning review](2-data-cleaning/review-cleaning.ipynb) |
| Review detector and reader training | [Training review](3-training/review-training.ipynb) |
| Inspect detection metrics and OCR mistakes | [Validation review](4-validation/review-validation.ipynb) |
| Locate and read a register | [Meter demo](5-meter-demo/meter-demo.ipynb) |

## Data and evaluation

- The expected archive is `.local-data/dryad/Word-Wheel_Water_Meter_Dataset.zip`. The local detection subset has 32,707 train and 13,391 test image-mask-label pairs. The recognition subset has 14,422 train crops and 2,400 test crops. [Dryad release](https://datadryad.org/dataset/doi:10.5061/dryad.7d7wm3860)
- Both pipelines reserve roughly 10% of eligible publisher training data for validation with seed 173 and audit exact pixel duplicates. Unreadable detection examples and invalid masks are listed in the audit by split. Recognition cleaning reports malformed training transcriptions and stratifies validation by wheel count. Dryad provides no physical-meter IDs for this split procedure.
- Report detector mAP, precision and recall against the mask-derived boxes. Compare the stock and fine-tuned readers using exact match and character error rate on the same published crops. Validation selects the OCR checkpoint by exact match, then by character errors, keeping stock on a tie. The archive does not provide verified links between detection images and crop transcriptions, so the full-photo demo has no official end-to-end exact-match score.
- All generated v2 inputs, weights, and reports go under `.local-data/dryad-v2/`. Use a fresh `--runs` directory for a failed smoke retry or a new batch size, and pass that directory to training and validation. To demo an alternate report directory, use `--validation PATH_TO_VALID_JSON` and `--detector-report PATH_TO_DETECTOR_VALID_JSON`.
