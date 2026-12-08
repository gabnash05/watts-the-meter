# Watt's the Meter?

## Goal and scope

A resident photographs a meter from wherever they can comfortably stand. The system locates the cumulative consumption display and proposes the reading. The resident compares the digits with the crop and confirms or corrects them. The first demo must read electricity meters with both LCDs and mechanical rolling-digit counters. The agreed v3 scope also includes water meters with numeric displays. V3 evaluates PARSeq-Tiny with RF-DETR Nano and YOLO11n. See the [v3 model workflow](../src-v3/README.md) for the available labeled inputs and the demo review gate.

The CSC173 deliverable is evidence that fine-tuning improves meter reading from imperfect phone photos. The preferred classroom demo runs inference on the laptop through a phone-accessible web page. The phone uploads a photo and displays the crop and predicted reading returned by the laptop. If time runs short, a laptop notebook shows the original photo, crop and reading using the same inference pipeline. Accounts, dashboards and billing features come after model review.

## Proposed inference pipeline

```mermaid
flowchart LR
    A[Original phone photo] --> B[Locate reading window on resized image]
    B --> C[Map corners back to original pixels]
    C --> D[Crop with padding and straighten if angled]
    D --> E[Read digit sequence and decimal]
    E --> F{Reading clear enough?}
    F -->|Uncertain| G[Ask for closer photo or manual entry]
    F -->|Candidate| H[Show crop and value for confirmation]
    H --> I[Store verified reading with meter and date]
```

Train the detector to locate the consumption register amid serial numbers, stickers and blank wall. For a cycling LCD, prompt the user to photograph the cumulative kWh screen. The user selects the screen and confirms the extracted reading against the crop. Preserve the original transition label when a wheel sits between digits. Derive its billing value using the documented convention for that meter. If the value remains ambiguous, use the example to evaluate retake handling and exclude it from numeric training targets. Keep leading zeros in the transcription and establish the decimal convention for each meter before converting to kWh or cubic metres. Pointer dials would require pointer-reading labels and a separate experiment.

Cropping preserves the original digit detail. When a digit is unreadable, show the crop and offer a closer or angled retake, with manual entry available. Preserve the original model outcome when scoring a corrected or manually entered value. Use development photos to tune the retake decision. Include examples with off-centre framing, tilt, rotating wheels, reflections and small displays. Only apply training distortions that preserve the labeled reading.

## Which models to fine-tune

| Experiment | Training and comparison | Decision it supports |
|---|---|---|
| Baseline | Run a pretrained OCR pipeline on full images and its recognizer on manually marked crops. | Measures the initial recognition error and the effect of isolating the display. |
| Optional follow-up: one-pass digit detector | Fine-tune a small pretrained YOLO detector for individual digits on full photos. Group detections into a register and sort along its reading direction. Validate decimal handling separately. | Tests whether a single pass can recover the whole reading despite clutter and small digits. |
| Two learned models, recommended starting design | Fine-tune a small pretrained detector for the display using boxes or corner labels. Fine-tune a pretrained PaddleOCR text recognizer on display crops paired with reading strings. Compare the stock and tuned reader on identical crops. | Allows full photos and crop-only data to contribute to different stages. The user can inspect the exact region that produced the reading. |

The local training GPU is an NVIDIA GeForce GTX 1650 Ti with 4 GiB of VRAM. Train the detector and reader separately. Start with lightweight pretrained models and measure peak memory on a small batch before choosing batch size or input resolution. First evaluate the same fine-tuned reader with fixed weights and decoding on three inputs from every validation photo: the full frame, a manual display crop, and the predicted display crop. Count detector misses as end-to-end failures. Use the paired results to decide whether a separate one-pass digit detector warrants training. Use comparable splits and full-resolution originals for all experiments. Feed the reader imperfect detector crops as well as annotated crops during development. Compare the alternatives on full validation photos. Review exact numeric accuracy, retake rate and representative failures separately for LCDs and rolling counters with the project owner, who decides whether to start the upload page. The two-stage approach has published precedent and a measurable benefit from correcting perspective. [Copel-AMR study](https://www.inf.ufpr.br/lazjunior/papers/laroca2021towards.pdf) · [PaddleOCR recognition models](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html)

## Candidate labeled data

| Source | Detector supervision | Reader supervision and proposed use |
|---|---|---|
| [Copel-AMR](https://github.com/raysonlaroca/copel-amr-dataset) | 12,500 Brazilian electricity field photos, including 2,500 illegible or faulty examples. Counter corners support cropping and straightening. | 10,000 legible five-digit readings with digit boxes. Best primary candidate for both stages. Academic access requires an authorized institutional signature. |
| [UFPR-AMR](https://web.inf.ufpr.br/vri/databases/ufpr-amr/) | 2,000 full electricity-meter photos from three cameras in a warehouse, with counter boxes. | Five-digit readings and digit positions. Useful controlled-data comparison. Academic access through the authors. |
| [YUVA EB](https://data.mendeley.com/datasets/fnn44p4mj8/1) | 169 raw digital electricity-meter photos with COCO annotations. Derive a reading box from the annotated digits after inspecting label coverage. | Seven-segment digits. Small downloadable CC0 starting set and useful LCD check. Verify decimal labels before constructing reading strings. |
| [Pakistan electricity study](https://www.sciencedirect.com/science/article/pii/S2590123026024047) | 20,000 screen annotations from full electricity photos. | 84,632 digit annotations reported. Request-only. Inspect the released label schema and split before counting usable readings. |
| [Dryad water meters](https://doi.org/10.5061/dryad.7d7wm3860) | 32,714 training images with reading-region masks. | 14,422 labeled training crops across five- and six-digit rolling displays. Prioritize these crops for digit reading and measure transfer on held-out rolling-digit electricity meters. The mask-to-box examples are available for review before selecting this source for localization training. |
| [SCUT-WMN](https://github.com/HCIILAB/Water-Meter-Number-DataSet) | Use as a reader dataset. | 6,000 water-register samples with digit sequences including mid-rotation labels. Reconcile their meaning with our transcription convention before pooling. Noncommercial research. |
| [WMeter5K](https://github.com/ZZZHANG-jx/WMeter-Reader) | 5,000 images from cameras mounted on water meters, with wheel and pointer boxes. | Per-component and full readings. Candidate for a later pointer experiment. Fixed framing limits its value for evaluating distant handheld photos. |
| [Reading Meter Numbers in the Wild](https://artelab.dista.uninsubria.it/res/research/papers/2019/2019-DICTA-Calefati-Meter.pdf) | Authors describe a crop-only release. | Mixed utility digit crops. Current download unverified. Keep as a lead. |

The counts above describe published datasets. Access, file contents, compatibility and overlap still need verification. Preserve official test sets. Inspect examples for decimal conventions, different register lengths, household identifiers and duplicate images before pooling. Begin the electricity experiments with downloadable labeled data, starting with YUVA EB. Pursue access to Copel-AMR and the Pakistan electricity dataset in parallel. Track which display types the available training and test data actually cover.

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

Primary metric is the proportion of full photos where the predicted and reference consumption values match exactly after decimal normalization. For example, 001234.5 and 1234.5 both count as correct, while 12345 is wrong. Preserve the displayed transcription and crop for verification. Report exact accuracy on manual crops to isolate reader errors. Also report display localization success, fraction requiring retakes, accuracy among accepted readings, and runtime on the actual demo device. Break results down by electricity versus water, rolling versus LCD, and near versus distant captures. Use validation evidence for the app decision. Reserve final test results for reporting after model selection.

## Later application

Save the confirmed value with meter ID, unit and capture date. Use the difference between verified readings to estimate consumption. For a boarding-house tenant, multiply projected cycle consumption by the entered price per kWh. At mid-cycle signup, the tenant can enter the closing reading and date from the previous bill for the same meter. Use these as the opening record for this cycle. Calculate daily usage as (latest verified reading minus cycle opening reading) divided by elapsed days. For each cycle, the tenant enters the expected next reading date. Multiply the daily average by the days between the opening date and that expected date to project total kWh. Show earlier bills alongside the estimate for context. A projection requires a positive elapsed interval. Compare estimates with previous actual bills when available and handle meter replacements or rollovers before computing differences. The forecast is a separate software feature with its own error measure.

## Local testing and remaining checks

Use labeled datasets for training and held-out electricity photos for testing both display types. One rolling-digit electricity meter at the boarding house is readily available for an optional live phone-photo demo. Local data collection is optional. During the data audit, verify access, display coverage, and decimal and transition labels before selecting training examples.
