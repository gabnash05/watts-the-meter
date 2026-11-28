# Watt's the Meter?

## Goal and scope

A resident photographs a meter from wherever they can comfortably stand. The system locates the cumulative consumption display and proposes the reading. The resident compares the digits with the crop and confirms or corrects them. Electricity is the primary use case. Water meters with similar numeric displays are a candidate extension. The initial display scope and local photo access await the project owner's decision.

The CSC173 deliverable is evidence that fine-tuning improves meter reading from imperfect phone photos. A notebook that displays the photo, predicted crop and reading is sufficient for the model demo. Accounts, dashboards and billing features come after model review.

## Proposed inference pipeline

```mermaid
flowchart LR
    A[Original phone photo] --> B[Locate reading window on resized image]
    B --> C[Map corners back to original pixels]
    C --> D[Crop with padding and straighten if angled]
    D --> E[Read digit sequence and decimal]
    E --> F{Readable and correct register?}
    F -->|Uncertain| G[Ask for closer photo or manual entry]
    F -->|Candidate| H[Show crop and value for confirmation]
    H --> I[Store verified reading with meter and date]
```

Train the detector to locate the consumption register amid serial numbers, stickers and blank wall. Retain enough context to identify the kWh register on a cycling LCD. Ask for the cumulative-energy screen if the photo shows another register. Keep leading zeros in the transcription and establish the decimal convention for each meter before converting to kWh or cubic metres. Pointer dials would require pointer-reading labels and a separate experiment.

Cropping preserves the original digit detail. A distant shot with too few pixels or digits hidden by glare needs another capture. Use development photos to tune the retake decision. Include examples with off-centre framing, tilt, rotating wheels, reflections and small displays. Only apply training distortions that preserve the labeled reading.

## Which models to fine-tune

| Experiment | Training and comparison | Decision it supports |
|---|---|---|
| Baseline | Run a pretrained OCR pipeline on full images and its recognizer on manually marked crops. | Measures the initial recognition error and the effect of isolating the display. |
| One learned model | Fine-tune a small pretrained YOLO detector for individual digits on full photos. Group detections into a register and sort along its reading direction. Validate decimal handling separately. | Tests whether a single pass can recover the whole reading despite clutter and small digits. |
| Two learned models, recommended starting design | Fine-tune a small pretrained detector for the display using boxes or corner labels. Fine-tune a pretrained PaddleOCR text recognizer on display crops paired with reading strings. Compare the stock and tuned reader on identical crops. | Allows full photos and crop-only data to contribute to different stages. The user can inspect the exact region that produced the reading. |

Use comparable splits and full-resolution originals for all experiments. Feed the reader imperfect detector crops as well as annotated crops during development. Choose the simplest approach that meets the agreed accuracy and retake targets on full phone photos. The two-stage approach has published precedent and a measurable benefit from correcting perspective. [Copel-AMR study](https://www.inf.ufpr.br/lazjunior/papers/laroca2021towards.pdf) · [PaddleOCR recognition models](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html)

## Candidate labeled data

| Source | Detector supervision | Reader supervision and proposed use |
|---|---|---|
| [Copel-AMR](https://github.com/raysonlaroca/copel-amr-dataset) | 12,500 Brazilian electricity field photos, including 2,500 illegible or faulty examples. Counter corners support cropping and straightening. | 10,000 legible five-digit readings with digit boxes. Best primary candidate for both stages. Academic access requires an authorized institutional signature. |
| [UFPR-AMR](https://web.inf.ufpr.br/vri/databases/ufpr-amr/) | 2,000 full electricity-meter photos from three cameras in a warehouse, with counter boxes. | Five-digit readings and digit positions. Useful controlled-data comparison. Academic access through the authors. |
| [YUVA EB](https://data.mendeley.com/datasets/fnn44p4mj8/1) | 169 raw digital electricity-meter photos with COCO annotations. Derive a reading box from the annotated digits after inspecting label coverage. | Seven-segment digits. Small downloadable CC0 starting set and useful LCD check. Verify decimal labels before constructing reading strings. |
| [Pakistan electricity study](https://www.sciencedirect.com/science/article/pii/S2590123026024047) | 20,000 screen annotations from full electricity photos. | 84,632 digit annotations reported. Request-only. Inspect the released label schema and split before counting usable readings. |
| [Dryad water meters](https://doi.org/10.5061/dryad.7d7wm3860) | 32,714 training images with reading-region masks. | 14,422 labeled training crops across five- and six-digit rolling displays. Downloadable. Test whether adding these crops improves electricity-wheel accuracy or only water performance. |
| [SCUT-WMN](https://github.com/HCIILAB/Water-Meter-Number-DataSet) | Use as a reader dataset. | 6,000 water-register samples with digit sequences including mid-rotation labels. Reconcile their meaning with our transcription convention before pooling. Noncommercial research. |
| [WMeter5K](https://github.com/ZZZHANG-jx/WMeter-Reader) | 5,000 images from cameras mounted on water meters, with wheel and pointer boxes. | Per-component and full readings. Candidate for a later pointer experiment. Fixed framing limits its value for evaluating distant handheld photos. |
| [Reading Meter Numbers in the Wild](https://artelab.dista.uninsubria.it/res/research/papers/2019/2019-DICTA-Calefati-Meter.pdf) | Authors describe a crop-only release. | Mixed utility digit crops. Current download unverified. Keep as a lead. |

The counts above describe published datasets. Access, file contents, compatibility and overlap still need verification. Preserve official test sets. Inspect examples for decimal conventions, different register lengths, household identifiers and duplicate images before pooling. If access to the larger electricity collections is delayed, prototype with YUVA EB and document the remaining electricity coverage gap.

## Evaluation and delivery order

```mermaid
flowchart TD
    A[Audit labels and obtain data] --> B[Freeze splits by physical meter where identifiable]
    B --> C[Benchmark stock OCR and fine-tune candidates]
    C --> D[Compare manual crops, predicted crops and full-photo results]
    D --> E{Model evidence accepted?}
    E -->|More work| F[Inspect failures and revise using development data]
    F --> C
    E -->|Yes| G[Build verification and reading history]
    G --> H[Add billing-cycle projection]
```

Select models on validation data. Reserve a final test set of previously unseen physical meters, ideally including local handheld photos. If the same meter appears at several distances, keep all those photos together. If only one local device is available, report its result as a case study. Keep the final test set outside development iterations.

Primary metric is the proportion of full photos with the entire reference reading correct, including decimal placement. Report exact accuracy on manual crops to isolate reader errors. Also report display localization success, fraction requiring retakes, accuracy among accepted readings, and runtime on the actual demo device. Break results down by electricity versus water, rolling versus LCD, and near versus distant captures. Agree on acceptable exact accuracy and retake rate before final testing.

## Later application

Save the confirmed value with meter ID, unit and capture date. Use the difference between verified readings to estimate consumption. Use billing-cycle dates, previous usage and a configured utility rate schedule to project the bill. A basic projection can extrapolate daily usage to cycle end. Compare estimates with previous actual bills when available and handle meter replacements or rollovers before computing differences. The forecast is a separate software feature with its own error measure.

## Open decisions

First resolve supported displays and local data access. Then settle label conventions, minimum evidence for moving to the app, available training hardware and demo-device constraints. Billing rules depend on the utility selected later.
