# Watt's the Meter? v4

V4 combines the detector and reader inventories, adds real wider views for matched Dryad and electricity crops, and screens training recipes for a shared YOLO11n detector and the PARSeq-Tiny reader.

Start with the [dataset audit notebook](0-data-exploration/meter-photo-audit.ipynb), prepare and validate the inventories, then open the [40-recipe notebook](3-training/meter-recipe-trials.ipynb). V4 writes its data and trial results under `.local-data/v4/`. The reader trials load the existing v3 checkpoint, PARSeq source, and Python package overlay as inputs.

## Follow the training notebooks

Start with the [environment and data prerequisites](../../notebooks/README.md). Run the photo audit above, then use the table in order. For steps 1–5 choose the individual commands in the notebooks or the single PowerShell command below. Skip the first two when reusing complete match evidence.

| Step | Notebook | What to inspect |
| --- | --- | --- |
| 1 | [Replay](../../notebooks/v4-01.ipynb) | Candidate retrieval and pixel evidence |
| 2 | [Align](../../notebooks/v4-02.ipynb) | Orientation and geometric agreement |
| 3 | [Widen](../../notebooks/v4-03.ipynb) | Margins and image boundaries |
| 4 | [Consolidate](../../notebooks/v4-04.ipynb) | Box conversion, digit strings and splits |
| 5 | [Audit](../../notebooks/v4-05.ipynb) | Inventory integrity and leakage checks |
| 6 | [Screen recipes](../../notebooks/v4-06.ipynb) | Learning rates, frozen layers, sample sizes and limits |
| 7 | [Train detector](../../notebooks/v4-07.ipynb) | YOLO labels, augmentation and validation history |
| 8 | [Train reader](../../notebooks/v4-08.ipynb) | Crop alternation, patience and checkpoint selection |
| 9 | [Validate](../../notebooks/v4-09.ipynb) | Full photos, annotated crops and detected crops |

Use the [shared benchmark](../../notebooks/compare.ipynb) for comparisons across versions. It applies additional exclusions to keep the evaluation photos common across models.

## Wider Dryad reader crops

The detection and recognition archives have separate IDs. Run the full dataset command below with `-RematchDryad` to rebuild the photo-to-crop evidence.

The first pass replays the [authors' crop transform](https://github.com/100000000Bo/water_meter_dataset_technical_validation_python_project/blob/main/preprocess/digit_seg.py) and checks pixel agreement in all three horizontal thirds. The second searches normalized register images in both orientations and checks the alignment at full crop resolution. Both use approximate candidate retrieval. Unresolved crops may still have source photos. The export requires consistent labels and split membership, one source photo per reference, and room to widen the crop along its reading axis without adding artificial border pixels.

The local manifest at `.local-data/v4/dryad-pairs/wider-reader.jsonl` records the original archive members, digit string, split, image path, crop corners, horizontal margins and matching method. Paths in the manifest are relative to its directory. Only the training split is eligible for future fine-tuning. The results apply to a matched subset and preserve the original separate Dryad benchmark.

## Consolidated detector and reader inventories

From the project root, run `./src/v4/1-data-preparation/prepare_consolidated.ps1`. The script reuses the full Dryad match evidence, regenerates the wider views, rebuilds both inventories, then validates the result. Use `-RematchDryad` to regenerate the matching evidence before export. The Russian register CSV belongs at `.local-data/v4/photo-audit/russian-registers.csv`.

| Step | Script | Result |
| --- | --- | --- |
| 1 | `1-data-preparation/step_01_replay_dryad.py` | Reproduce the publisher's crop transform and compare pixels. |
| 2 | `1-data-preparation/step_02_align_dryad.py` | Search for additional full-photo matches using geometric alignment. |
| 3 | `1-data-preparation/step_03_export_wider_crops.py` | Export one wider view per eligible Dryad match. |
| 4 | `2-data-cleaning/step_04_consolidate.py` | Normalize boxes, readings and split names. Assemble the detector, reader and numeric-audit inventories. |
| 5 | `2-data-cleaning/step_05_validate.py` | Check geometry, split isolation, assets and counts. Save an audit with coverage by width and source. |

Outputs are under `.local-data/v4/consolidated/`. Image paths are relative to `.local-data`. Russian images are referenced by ZIP member. V4 shares the audited v1 and v2 source exports. The [v3 workflow](../v3/README.md) documents the baseline trainers separately.

The detector inventory includes full photos with register boxes. The reader inventory uses one record per labeled reading with its tight crop and a wider alternate when available. A single row can therefore refer to two input images. The Russian reading inventory preserves the publisher's numeric value for audit and evaluation. The exact-string reader inventory requires visible wheel transcriptions, which are unavailable for those photos.

Existing dataset splits are retained. Russian photos are grouped by encoded file checksum and byte size and ordered by those fingerprints for a reproducible 80/10/10 split. Physical-meter identifiers are unavailable for that split. Known Dryad photo/crop conflicts are excluded from the affected training inventory when the corresponding record falls into a held-out split. Unresolved Dryad links limit claims about cross-stage split independence.

For a crop-width comparison, score each tight and wide view against the same digit string and report the result by source and digit count. Use the paired test rows for the final comparison. The preparation audit checks data consistency and coverage. Reader accuracy on these inputs requires an inference evaluation.

## Screen training recipes

Open [the recipe notebook](3-training/meter-recipe-trials.ipynb) after running the consolidated data audit. The notebook drives `recipe_trials.py` in the pinned CUDA environment and uses `recipe_data.py` to sample the train and validation inventories and convert the mini detector split to YOLO format. Run the batch cell to execute all 20 detector recipes in order, or set its model to `"reader"` for the 20 reader recipes. The single-recipe cell remains available for baselines and individual runs. Each recipe trains on 30 labeled items in eight batches and the notebook enforces the 60-second training limit separately from setup and validation.

Suggested confirmation phase after reviewing the notebook: take up to three completed recipes per model and rerun from their original initialization, using seeds 173 and 174. Use 48 training photos per detector source and 200 labeled reader examples (49 YUVA, 7 SIPL, and 36 Dryad in each five/six-wheel by paired/unpaired group). Compare on larger validation samples and keep the same examples across recipes within each seed. In the full runs, preserve audited splits and one view per reader record per epoch. Alternate the view for paired rows. Review the shared YOLO checkpoint by utility on the validation split. Select the reader using paired tight/wide exact match and CER, and require tight-crop accuracy to hold. Start full training from the declared initial weights. Reserve the test split for the selected checkpoints and score the actual detector-to-reader path wherever a verified transcription is available.

## Full training

See [the full-dataset training guide](3-training/README.md) for the detector and reader scripts, settings, and run commands.

## Validation

See the [model validation guide](4-validation/README.md) for training curves, held-out scoring, and report commands.
