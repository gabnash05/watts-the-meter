# Dataset cleaning

The cleaner reads both default prepared exports and leaves their source files intact. The local audit is under `src-v1/2-data-cleaning/.local-data/audit`. Open [review-cleaning.ipynb](review-cleaning.ipynb) with the project Python environment and run the setup, filters, and gallery cells.

Start with overlap, then `conflicting_readings`. For individual photos or crops, choose sample and filter by a reason such as `possible_blur`, `possible_glare_or_bright_background`, `tiny_crop`, `tiny_window`, or `check_for_stock_watermark`. The watermark flag asks you to inspect SIPL images. It does not claim a watermark is present. Wheel transition and publisher reversal flags provide context. The notebook also shows prepared window boxes or digit strings beside each example.

The cleaner excludes broken files and unusable labels. Exact duplicates are identified by exported file bytes. Matching labels keep one copy, with test ranked above validation and train. Identical crops with different digit strings are quarantined until the reading is confirmed. After review, crops with identical decoded pixels and matching confirmed readings keep one copy even when their file bytes differ. The blur and brightness scores use training data from the same source, with cutoffs at the bottom and top five percent respectively. They flag possible issues for review. The cleaner preserves readable difficult cases and leaves Dryad training-only.

The notebook saves case IDs, actions, and notes in `src-v1/2-data-cleaning/.local-data/review-decisions.json`. After confirming the review, share that file so the decisions can be applied. An export applies decisions only when given the explicit `--decisions` path. Confirmed cross-split overlaps exclude the lower-priority split copy and preserve the held-out split. Remaining unconfirmed visual matches stay eligible. A review file must match the current audit.

```powershell
# Use a fresh --output path if the audit directory already exists.
.\.venv\Scripts\python.exe .\src-v1\2-data-cleaning\clean_datasets.py audit
.\.venv\Scripts\python.exe .\src-v1\2-data-cleaning\clean_datasets.py export --limit-per-source-split 7
```

The bounded export defaults to `.local-data/prepared-clean-sample`. After the review, omit `--limit-per-source-split` and pass `--decisions` with the confirmed file to export to `.local-data/prepared-clean`. Use `--output` to choose another new directory. Both exports preserve source splits and include rebuilt COCO annotations or recognition labels, a manifest, counts, and an exclusion log.

## Clean the Dryad localization variant

Build `localization-dryad` with the [preparation script](../1-data-preparation/README.md) first. This command checks the Dryad photos and boxes with the same structural and duplicate checks as the electricity detector and records visual flags for review. It inherits the reviewed exclusions from the existing full cleaned electricity baseline and verifies that its retained electricity photos, labels, and splits match the baseline.

```powershell
.\.venv\Scripts\python.exe .\src-v1\2-data-cleaning\clean_datasets.py export --localization-dryad
```

The variant is written to `.local-data/prepared-clean/localization-dryad` beside `localization` and `reading-digits`. The variant has its own summary, exclusions, and review cases. The existing root summary belongs to the original two-dataset export.
