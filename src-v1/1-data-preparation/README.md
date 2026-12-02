# Dataset preparation

The two builders combine the local source exports for electricity-meter reading. They read the archives directly and write new datasets under `.local-data/prepared` on the project drive by default.

## Source selection

| Source | Reading-window localization | Digit reading |
| --- | --- | --- |
| EMR v3 | Annotated reading windows, including photos with multiple windows | No verified whole-reading strings in this export |
| SIPL Electricity Meter v4 | Annotated LCD and rolling register boxes | Eleven manually corrected rolling readings |
| YUVA-EB v1 | Window derived from the union of each photo's digit boxes | LCD strings derived from digit boxes ordered left to right |
| Dryad Word-Wheel | Optional training-only comparison using boxes derived from detection masks | Five- and six-digit water meter crops in the default training set |
| WattWise | Omitted because the explored export reused SIPL photos | Omitted because the explored export reused YUVA reading photos |

The source paths below are relative to `.local-data`. The electricity archives participate in the shared split audit for both builders. The digit reader opens Dryad by default. The localization builder opens Dryad with `--include-dryad`. Use `--electricity-only` for a comparison build using only electricity crops.

| Source | Local inputs | Terms listed by source |
| --- | --- | --- |
| EMR | `emr/EMR.v3i.coco.zip` | MIT in the export README |
| SIPL | `sipl/Electricity meter.v4i.coco.zip` | CC BY 4.0 in the export README |
| YUVA-EB | `yuva-eb/RAW IMAGES.zip` and `yuva-eb/export-coco-2019-06-11T14_40_00.348423.json` | CC0 1.0 |
| Dryad | `dryad/Word-Wheel_Water_Meter_Dataset.zip` | CC0 1.0 |

The SIPL corrections are versioned beside the scripts in [sipl-rolling-reading-labels.json](sipl-rolling-reading-labels.json). This sidecar contains the manually reviewed digit strings and exclusions.

The scripts record source URLs and terms in `summary.json`. Review SIPL attribution and the provenance of visible stock-watermarked images before redistribution or deployment.

## How the builders combine labels

- **Localization.** EMR and SIPL use the publisher's window geometry. The YUVA window uses the digit union plus padding equal to 12% of the union height on each side, clipped to the photo. Each valid window becomes a COCO box in the single `reading_window` class with absolute x, y, width, and height. Photos without a usable window are excluded because they have no verified negative label. The source mix contains both hand-labeled windows and derived windows, which can differ in how much of the display they enclose. Output annotations are in train, valid, and test directories beside their images.
- **Digit reading.** Each YUVA crop uses the same window as the localization export. Each reviewed SIPL crop uses its single analog register box. PaddleOCR recognition labels store the split-relative crop path, a tab, and the digit string. Leading zeros and variable lengths are preserved. Decimal position remains a separate evaluation target. The source archive is left intact and the SIPL sidecar is checked against its archive checksum and original digit previews.
- **SIPL review.** The 11 usable corrections stay in the original splits, with seven train, two validation, and two test readings. Four unreadable cases are explicitly excluded from reading, with two in train and two in validation. Unreviewed SIPL photos require a full transcription to enter the reader. The localization builder can still use their valid register boxes. The reader manifest records wheel-transition status from the review.
- **Dryad training crops.** The default reader includes the publisher's train recognition crops and retains the publisher's reversal and half-wheel flags. Validation and test contain electricity crops only. Water imagery differs in register appearance and can dominate by count. Use `--electricity-only` to compare training with and without Dryad on the same electricity holdout.

## Splits and evaluation

EMR and SIPL retain their published split assignments where possible. YUVA groups are assigned approximately 70/15/15 with seed 173. Both builders audit the complete electricity catalog before applying any sample limit. Exact image copies and any physical-meter groups supplied through `--meter-groups` are considered together. A group spanning published splits keeps its most held-out split, in order of test, validation, then train. Conflicting lower-priority published entries are excluded, and equivalent exact copies are deduplicated during export.

To supply identities, pass the same CSV with columns `source_key` and `meter_group` to both scripts. Use the source keys from `split-map.jsonl`, such as `sipl/train/9`. Assign the same `meter_group` value to photos confirmed to show the same physical meter. Cross-split photos with nearby perceptual hashes appear in `suspected-duplicates.jsonl` for review. Resized, cropped, or visually changed copies and repeated photos of the same meter can still escape this check. The available archives lack complete meter identities, so the resulting holdout is provisional.

Report detector results by source and reader exact-match results separately for LCD and rolling displays, including their test counts. Use the same verified electricity images when comparing the reader on full photos, manual crops, and detector crops. The merged dataset can support initial fine-tuning. Deployment requires evidence on independent target meters, especially rolling wheels in transition. The current SIPL reader test has only two manually verified readings.

## Run and inspect

Run from the project root with the existing Python environment. These first commands audit or build bounded samples.

```powershell
.\.venv\Scripts\python.exe .\src-v1\1-data-preparation\prepare_localization.py --dry-run
.\.venv\Scripts\python.exe .\src-v1\1-data-preparation\prepare_reading.py --dry-run
.\.venv\Scripts\python.exe .\src-v1\1-data-preparation\prepare_localization.py --limit-per-source-split 7
.\.venv\Scripts\python.exe .\src-v1\1-data-preparation\prepare_reading.py --limit-per-source-split 7
.\.venv\Scripts\python.exe .\src-v1\1-data-preparation\prepare_reading.py --electricity-only --limit-per-source-split 7
.\.venv\Scripts\python.exe -m unittest discover -s src-v1/1-data-preparation -p "test_*.py" -v
```

When ready for a full export, run the corresponding builder without `--dry-run` or `--limit-per-source-split`. The default destinations under `.local-data/prepared` are `localization` and `reading-digits`. The electricity-only comparison writes to `reading-digits-electricity-only`. Bounded output names end in `-sample`. Use `--output` with a fresh directory for repeat runs. Use `--data-root` to point to a different archive root.

| Audit file | Contents |
| --- | --- |
| `summary.json` | Counts by source and split, exclusions, source versions, and source terms |
| `manifest.jsonl` | Exported rows with their source photo or crop, label method, and geometry |
| `split-map.jsonl` | Assignment, published split, and known meter group for each cataloged electricity photo |
| `suspected-duplicates.jsonl` | Perceptually similar electricity photo pairs across different assigned splits |
| `exclusions.jsonl` | Skipped records and validation findings with reasons |

A dry run prints the summary and writes no output directory. A bounded build writes a sample of eligible records and keeps the complete electricity split audit.

## Dataset cleaning

See the [dataset cleaning guide](../2-data-cleaning/README.md) for the audit, review notebook, and cleaned export commands.

## Localization comparison with Dryad

The electricity-only detector is the baseline. The variant adds 448 seed-selected Dryad detection training photos by default. With the current 673 cleaned electricity training photos, this keeps the Dryad share just under 40%. If the electricity count changes, set the Dryad cap to the floor of two-thirds of the cleaned electricity training count. Each mask is paired with its source photo and converted to the tight rectangle around the register. The builder checks mask dimensions, excludes unusable or duplicate pairs, and records the original mask and challenge flags in the manifest. Validation and test retain their electricity-only assignments.

```powershell
.\.venv\Scripts\python.exe .\src-v1\1-data-preparation\prepare_localization.py --include-dryad
```

This writes `.local-data/prepared/localization-dryad`. Use `--dryad-count` to override the default for a fresh export. See the [cleaning guide](../2-data-cleaning/README.md) to apply the existing electricity review to the variant.
