# Shared validation benchmark

Run these commands from the Watt’s the Meter repository root with Python 3.12 and Pillow. The model workers use the existing detector and PaddleOCR environments in `.local-data/training/`. Keep the checkpoints, source exports, and v3 runtime overlay available.

```powershell
$python = '.local-data/training/detector-env/Scripts/python.exe'
& $python -B src/validation/compare.py audit
& $python -B src/validation/compare.py evaluate --audit '<path to audit.json>'
```

The audit rebuilds the training membership from saved configurations, materialized inputs, and recorded dataset fingerprints. It excludes training IDs, linked Dryad photos and crops, reviewed electricity meter groups, and exact decoded-pixel overlaps. It may take time to decode the training union. It keeps source counts and exclusion reasons and uses the consolidated validation split. Unknown physical-meter identities and unresolved photo–crop associations limit the holdout claim.

Evaluation scores five detectors, five readers, and all 25 pairs. It runs one checkpoint per worker process, using CPU for RF-DETR Nano and GPU for the other checkpoints. It shares the same lossless crops across readers. The report shows detector and reader scorecards, the full-photo exact-match matrix, and original-photo confidence galleries. Model architectures, training sets, and recipes differ, so use the comparison to judge the saved checkpoints.

Open [the notebook](review-comparison.ipynb) to view saved results or run these commands from Jupyter. Unless you supply `--output`, artifacts are written to fresh directories under `.local-data/validation/model-comparison/`. Keep outputs and saved notebook cells containing photos local.
