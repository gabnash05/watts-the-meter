# Model selection and evaluation

Run `evaluate.py valid` to compare the three detectors with a common reader. Electricity ranks exact reads first and register coverage second. Water ranks coverage first and localization second. Use the saved selection and checkpoint fingerprints for test evaluation.

| Measurement | Validation | Held-out test |
| --- | --- | --- |
| Electricity full-photo exact reads with mixed YOLO11n | 23/26 | 26/27 |
| Water detections at IoU of at least 0.50 with Dryad YOLO11n | 300/300 | 500/500 |
| Water exact reads on separately labeled crops | 788/861 | 2,309/2,400 |

Dryad detector photos and reading crops have no verified pairing. See the [workflow](../README.md) for commands and the local report in `.local-data/v3/reports/results.md` for comparisons.
