# Validate and test the meter models

The evaluation scripts read completed checkpoints from the [training stage](../3-training/README.md). They write benchmark results, per-image predictions, and model choices under .local-data/validation/ on E:. The [validation notebook](review-validation.ipynb) opens the saved reference results. Its cells display reports and images. Use the scripts to run a new comparison. Start with **Guided examples from validation and test** for labeled windows, predicted boxes, and side-by-side OCR successes and mistakes.

## Run electricity validation

From the project root in PowerShell, use the same `WATTS_TRAINING_RUNS` directory you used for training. These commands use a fresh evaluation folder for your run.

```powershell
$base = Join-Path (Get-Location) '.local-data/training'
$env:WATTS_TRAINING_RUNS = Join-Path $base 'my-run'
$review = Join-Path (Get-Location) '.local-data/validation/my-run'
$det = Join-Path $base 'detector-env/Scripts/python.exe'
$rec = Join-Path $base 'reader-env/Scripts/python.exe'

& $det src-v1/4-validation/validate_detector.py compare --output $review
& $rec src-v1/4-validation/validate_reader.py compare --output $review
& $det src-v1/4-validation/validate_detector.py pair-valid --output $review
& $rec src-v1/4-validation/validate_reader.py pair-valid --output $review
.\.venv\Scripts\python.exe src-v1/4-validation/check_reports.py --output $review
```

The detector comparison uses identical electricity validation photos. It selects by recall at IoU 0.5 and confidence 0.25, then by reference crop coverage if recall ties. The reader comparison scores the stock recognizer and the tuned checkpoint on the same manual crops. It selects by exact digit-string accuracy, then by fewer character errors. If both tie, it keeps the stock reader.

## Run the held-out test after review

```powershell
& $det src-v1/4-validation/validate_detector.py pair-test --output $review
& $rec src-v1/4-validation/validate_reader.py pair-test --output $review
.\.venv\Scripts\python.exe src-v1/4-validation/check_reports.py --output $review --include-test
```

The same selected reader scores original-resolution full frames, manual crops, and detector crops. A detector miss is an end-to-end error. Test results include 27 verified readings, two from rolling electricity meters.

## Find the selected model artifacts

- Detector weights are recorded in `selection.json` under the selected variant's validation entry.
- The reader inference directory is recorded in `reader-selection.json` under selected.
- Use the paths produced by the scripts when wiring the app. The notebook displays the saved choices.

The default evaluation output is .local-data/validation/reference for the reference training runs. For a custom training directory, it defaults to a directory of the same name under .local-data/validation. Set `REVIEW` in the notebook setup cell to match a different --output. The report checker reads existing artifacts. It verifies selections and recomputes counts from their saved predictions without loading either model.
