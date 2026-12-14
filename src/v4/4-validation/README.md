# V4 model validation

Open the [validation walkthrough](../../../notebooks/v4-09.ipynb) for the scoring code, run controls and saved aggregate results.

From the Watt’s the Meter repository root, use the existing detector environment.

```powershell
$python = '.local-data/training/detector-env/Scripts/python.exe'
$validation = 'src/v4/4-validation/validate.py'
& $python -B $validation check
& $python -B $validation history
```

`check` verifies the histories, dataset fingerprints, validation paths, verified same-split pairs, and required checkpoint files without loading models. `history` builds the charts from completed epoch files and can be used during training. Use `--detector-run` or `--reader-run` to point at other run directories. Older reader histories can be charted when their per-epoch validation counts are available. Missing loss data is marked in the report. Evaluation requires a reader run with both checkpoint roles.

After training finishes and you are ready to benchmark, run:

```powershell
& $python -B $validation evaluate
```

This loads the v4 detector and the best-overall and best-wide checkpoints from the selected v4 reader run. GPU is the default. Use `--device cpu` to run on CPU. Evaluation uses the consolidated `valid` split. Reserve `test` for a separate benchmark after choosing the final checkpoints. Exact matches use digit transcriptions with leading zeros. Full-photo scores cover verified same-split photo and transcription pairs. Detector misses count as failed readings.

Open `index.html` in the reported directory. Each command creates a fresh report under `.local-data/v4/validation/`, except `check`, which only prints the preflight summary. To choose a destination for a report, pass `--output` with a new directory. The report includes figures, CSV tables, a provenance record and, for evaluation, per-example predictions and a sample of pipeline failures. Keep these artifacts local.

## Review in Jupyter

Open [review-validation.ipynb](review-validation.ipynb) in this checkout to view the latest saved evaluation, regenerate history, or run a fresh evaluation. The notebook calls the same CLI used above. The report includes up to three original photos each for the lowest- and highest-confidence guesses per v4 checkpoint. Detector examples include drawable candidates below the operating threshold. Reader examples rank guesses from detector crops on verified photo-to-transcription pairs and show the original photos with the crops. Keep notebook outputs containing photos local.
