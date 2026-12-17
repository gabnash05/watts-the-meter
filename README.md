# Watt’s the Meter? Reading Electricity and Water Meters from Smartphone Photographs

**CSC173 Intelligent Systems Final Project**

Mindanao State University – Iligan Institute of Technology

Kim Gabriel Nasayao · December 2026

[Presentation](https://youtu.be/-qBJC8Y9eIY) · [Slides](https://drive.google.com/file/d/1h_2l14wyUIWYjv5zQ6mQe8RD_snCRgWE/view?usp=sharing) · [Demo](https://youtu.be/grwy84yJbNY)

[Download trained weights](https://github.com/gabnash05/nasayao-csc173-repository/releases/download/watts-v4/watts-v4-weights.zip) · [Download matching source](https://github.com/gabnash05/nasayao-csc173-repository/releases/download/watts-v4/watts-source.zip) · [Verify downloads](https://github.com/gabnash05/nasayao-csc173-repository/releases/download/watts-v4/SHA256SUMS.txt) · [Run the app](showcase/README.md)

[Computer vision defense guide](docs/defense.md) · [Training notebooks](src/README.md) · [Compare models](src/validation/review-comparison.ipynb) · [Setup and source guide](docs/workflows.md)

## Abstract

A utility meter photograph often contains several numbers, including a serial number, a model identifier, and the cumulative reading. A reliable reading aid must identify the correct display and preserve every digit, including leading zeros. This project developed a two-stage system for electricity and water meters. A YOLO11n detector locates the register, and a PARSeq-Tiny recognizer transcribes a crop taken from the original photograph. The project consolidated 48,117 photographs with register annotations and 10,589 readings with digit transcriptions. On 3,568 validation photographs, the shared detector achieved 99.49% mean average precision at an intersection-over-union threshold of 0.50. The highest-scoring detection covered at least 95% of the annotated register in 91.03% of photographs. On 887 labeled validation crops, fine-tuning increased exact recognition from 42.95% to 94.14%. These experiments evaluate localization and transcription separately. The application displays the source crop beside the predicted reading so that users can inspect the digits and decimal position before saving a value. Establishing accuracy from an original photograph through the final reading requires a larger evaluation with linked transcriptions and distinct physical meters.

## Table of contents

- [Introduction](#introduction)
- [Related work](#related-work)
- [Methodology](#methodology)
- [Experiments and results](#experiments-and-results)
- [Demonstration](#demonstration)
- [Discussion](#discussion)
- [Ethical considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation and model weights](#installation-and-model-weights)
- [References](#references)

## Introduction

### Problem statement

Meters mounted above eye level or behind protective covers can be difficult to inspect directly. A photograph allows a resident to enlarge the display, but reflections, surrounding labels, and partially rotated wheels can still make transcription difficult. A single incorrect digit can materially change the consumption calculated from two successive readings.

### Objectives

1. Locate the cumulative reading window in photographs of electricity and water meters.
2. Measure how fine-tuning affects complete digit-string recognition on labeled register crops.
3. Integrate detection and transcription into a local application that supports visual verification, correction, and tracking of dated readings.

## Related work

Laroca et al. studied automatic meter reading under uncontrolled capture conditions and addressed the location and alignment of the counter before recognition [1]. That separation also makes it possible to diagnose whether a reading error begins with a misplaced crop or with transcription.

Bautista and Atienza introduced PARSeq, a scene-text recognizer that learns from different character prediction orders [2]. This project uses its compact variant to predict a sequence of digits. Zhao et al. provide separate water-meter images for region detection and character recognition under conditions including glare and obstruction [3]. The separation of those annotations determines which performance claims the data support.

## Methodology

### Data preparation

The dataset used for this project was built by mergind several datasets. The initial electricity workflow used YUVA-EB [5], SIPL, and EMR photographs. A water-meter benchmark then used the Dryad word-wheel dataset to evaluate localization and transcription independently. The consolidated workflow added Russian water-meter photographs for detection and trained a shared detector for both utilities. Only records with a verified visible digit string qualified for reader training. A numeric consumption value alone can omit leading zeros.

| Consolidated inventory | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Full photographs with register boxes | 30,917 | 3,568 | 13,632 | 48,117 |
| Transcribed register readings | 7,275 | 887 | 2,427 | 10,589 |

The two inventories overlap where a crop can be linked to a photograph. Their totals therefore cannot be added to obtain a count of unique photographs. The test columns describe the available partitions. The consolidated results below use validation data.

The preparation scripts converted Dryad segmentation masks into register boxes, checked image orientation and box geometry, and screened for duplicate pixels, conflicting annotations, and malformed labels. The Dryad workflow drew validation examples from the publisher’s training partition and retained the official test partition. The consolidated audit excluded known cross-split conflicts. For Russian photographs, the split used file fingerprints because physical meter identifiers were unavailable. The audit found no exact duplicate reader images between training and held-out partitions.

To recover additional context around a register, the preparation scripts reproduced the publisher’s crop transformation and checked candidate matches against original image pixels. Geometric alignment recovered further matches. A wider crop qualified only when the photograph and transcription agreed on split membership and sufficient real pixels surrounded the display. During training, 1,780 readings alternated between tight and wider views. Each reading contributed one view per epoch.

### Dataset examples

The following examples illustrate the two training tasks. The selection emphasizes differences in display type, orientation, lighting, and image quality. The number shown from each source does not reflect its proportion in the training set.

![Ten training photographs with yellow boxes marking the annotated registers, including LCDs and mechanical counters](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/detection-training.png)

*Figure 1. Register detection. The upper row contains three YUVA-EB and two SIPL photographs [5, 7]. The lower row contains five Dryad photographs [3]. Each yellow rectangle shows the training annotation used to locate the display.*

![Ten training crops labeled 13057, 63248, 0020903, 0087013, 019746, 00054, 00341, 01135, 017077, and 001983](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/reader-training.png)

*Figure 2. Digit recognition. Five YUVA-EB LCD crops appear above five Dryad mechanical register crops [3, 5]. Each label gives the target digit sequence. Leading zeros are retained, and decimal placement is handled separately.*

### System architecture

| Stage | Operation | Output |
| --- | --- | --- |
| Register localization | YOLO11n predicts a single class for the reading window [4]. | Register coordinates and confidence |
| Image extraction | Map the selected box to the original photograph and crop the display. | Register image retaining the available digit detail |
| Sequence recognition | Resize the crop to 32 × 128 pixels and decode it with PARSeq-Tiny. | Ordered characters with leading zeros preserved |
| Verification | Present the image and prediction together for crop, digit, and decimal correction. | User-confirmed reading, date, and utility |

### Training configuration

The models trained separately on an NVIDIA GeForce GTX 1650 Ti with 4 GiB of memory. Both runs used random seed 173. Detector augmentation included small rotations, translations, scale changes, and color variation. Flips were disabled to preserve digit orientation.

| Parameter | Shared YOLO11n | PARSeq-Tiny |
| --- | --- | --- |
| Initialization | COCO-pretrained YOLO11n | Pretrained PARSeq-Tiny |
| Input | 512-pixel detector input | 32 × 128 pixels |
| Batch size | 4 | 4 with two gradient accumulation steps |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.001 initial, cosine decay | 0.00005 peak, OneCycle |
| Precision | FP32 | Mixed FP16 |
| Completed epochs | 20 | 16 of 20, early stopping |
| Selected weights | Best detector validation fitness | Epoch 7, highest overall validation exact match across crop views |

The following condensed example shows the principal detector settings. The source archive includes the full training scripts, data checks, and validation code.

```python
YOLO(str(STOCK_YOLO)).train(
    data=str(data), epochs=20, imgsz=512, batch=4, nbs=16,
    optimizer="AdamW", lr0=0.001, cos_lr=True, seed=173,
    amp=False, fliplr=0, flipud=0, mosaic=0, mixup=0,
)
```

## Experiments and results

### Register localization

Intersection over union (IoU) measures the overlap between a predicted box and its reference. The first mAP column reports mean average precision at IoU 0.50. The second averages across thresholds from 0.50 to 0.95 in increments of 0.05. The coverage column counts photographs in which the highest-scoring box at confidence 0.25 or higher contained at least 95% of the annotated register area.

| Detector | Validation photographs | mAP@0.50 | mAP@0.50–0.95 | Register coverage ≥95% |
| --- | ---: | ---: | ---: | ---: |
| Shared YOLO11n | 3,568 | 99.49% | 78.92% | 3,248/3,568 (91.03%) |

The highest-scoring box reached IoU 0.50 in 3,551 of 3,568 photographs (99.52%). Of the 320 photographs below the 95% coverage threshold, 309 had a box that covered part of the register, four had a box with no overlap, and seven had no detection at the operating threshold.

### Effect of fine-tuning on recognition

Both PARSeq-Tiny checkpoints received the same 887 tightly cropped validation images. Exact match requires the entire predicted string to equal the reference. Character error rate (CER) divides the total insertions, deletions, and substitutions by the number of reference characters.

| Reader | Exact strings | Exact match | Character edits | CER |
| --- | ---: | ---: | ---: | ---: |
| Pretrained PARSeq-Tiny | 381/887 | 42.95% | 1,209/4,710 | 25.67% |
| Fine-tuned PARSeq-Tiny | 835/887 | 94.14% | 61/4,710 | 1.30% |

Fine-tuning yielded 454 additional correct readings, an increase of 51.18 percentage points computed from the original counts. The validation set also informed checkpoint selection, so this comparison estimates performance during model development.

![Training and validation box loss for YOLO11n and exact recognition on 887 tight validation crops across 16 PARSeq-Tiny epochs](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/v4-training.png)

*Figure 3. Detector box loss and reader exact match during training. The marker identifies the selected reader checkpoint.*

### Held-out evaluation of the earlier water-meter models

The Dryad-only experiment used 29,435 training photographs for detection and 7,748 training crops for recognition. On 13,391 held-out photographs, the water-specific YOLO11n achieved 99.50% mAP@0.50 and 84.24% mAP@0.50–0.95. The corresponding digit recognition experiment compared the pretrained and fine-tuned PP-OCRv5 models [6] on the same 2,400 held-out crops.

| Dryad test reader | Exact strings | Exact match | CER |
| --- | ---: | ---: | ---: |
| Pretrained PP-OCRv5 | 977/2,400 | 40.71% | 32.20% |
| Fine-tuned PP-OCRv5 | 2,332/2,400 | 97.17% | 0.64% |

These test results apply to the earlier water-specific models. The different image populations and evaluation splits preclude a direct ranking against the consolidated models.

### Prediction examples by stage

**Register detector.** The solid yellow outline marks the reference register. The dashed cyan outline shows the highest-scoring YOLO11n prediction. Both photographs come from the EMR validation partition [8]. A detection meets the localization criterion when its IoU reaches 0.50.

| Correct localization | Incorrect localization |
| --- | --- |
| ![The predicted and reference boxes closely align around the LCD](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/detector-correct.png) | ![The predicted box surrounds a lower number while the reference box marks the LCD above it](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/detector-incorrect.png) |
| **IoU 0.945** · The two boxes nearly coincide around the display. | **IoU 0.000** · The detector selected a row of printed digits below the display. |

**Digit reader.** PARSeq-Tiny received labeled validation crops from Dryad [3]. Using the reference crops isolates transcription from errors in the detector’s choice of region.

| Correct transcription | Incorrect transcription |
| --- | --- |
| ![Six-wheel register correctly read as 004909](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/reader-correct.png) | ![Six-wheel register labeled 000728 and transcribed as 000726](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/reader-incorrect.png) |
| Reference **004909** · Predicted **004909** | Reference **000728** · Predicted **000726** |
| The reader preserved both leading zeros and matched all six digits. | The reader transcribed the final 8 as 6. One substitution makes the complete reading incorrect. |

## Demonstration

[Presentation](https://youtu.be/-qBJC8Y9eIY) · [Slides](https://drive.google.com/file/d/1h_2l14wyUIWYjv5zQ6mQe8RD_snCRgWE/view?usp=sharing)

[Watch the project demonstration on YouTube](https://youtu.be/grwy84yJbNY).

The full demo shows the complete flow of the app, from scanning a meter to reviewing a reading and viewing the bill forecast.

### Review a reading

On **Scan**, choose the utility and upload a photograph. The **Review reading** screen displays the detected register beneath the predicted digits. The user can adjust the crop, repeat recognition, correct individual digits, and set the decimal point before saving the dated reading.

![Watt’s the Meter review screen showing the six predicted digits 004909, the detected register crop, and controls for correcting and saving the reading](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/review-ui.png)

*Figure 4. The application transcribed the full Dryad photograph as 004909. The displayed confidence is a model score. The user verifies the digits against the crop before saving.*

To reproduce this screen, enable **Dev mode** in **Settings**. Open **Test photos** on the Scan screen, select `train9692`, and choose **Read test photo**. The filename follows the publisher’s original training archive. The project assigned this photograph to validation.

### Forecast a bill

The **Bill forecast** screen uses dated readings for the selected household and utility. This demonstration uses nine simulated monthly electricity readings from April through December 2026. The cumulative register increased from 13,264 to 14,948 kWh over 244 days. The application divided the 1,684 kWh increase by the elapsed days and projected that daily average over the next 31-day billing cycle.

![Bill forecast for a simulated household with nine dated electricity readings, a usage graph, and a projected charge of ₱2,460.43](https://raw.githubusercontent.com/gabnash05/nasayao-csc173-repository/0f1e971955a695f4b88f26eb0d3a6d5e0e284547/final-project/images/forecast-ui.png)

*Figure 5. Simulated electricity history and application-generated forecast for December 20, 2026 through January 20, 2027. At an illustrative rate of ₱11.50 per kWh, the application projects 213.95 kWh and a charge of ₱2,460.43. It calculates the charge before rounding the displayed consumption.*

## Discussion

A box can overlap the register enough to count as a correct detection while still excluding part of the display. In 304 of the 3,551 photographs that met the IoU threshold, the predicted box covered less than 95% of the annotated register. A narrow crop can truncate the first or last digit. The review screen therefore lets users expand the crop and repeat recognition on the original pixels. A controlled comparison of predicted boxes with and without a small margin could establish whether the additional context improves exact recognition or introduces distracting text.

The difference between character error rate and exact match also matters for consumption tracking. The fine-tuned reader made 61 character edits across 4,710 reference characters, yet 52 of the 887 readings contained at least one error. A mistake in the most significant digit can change the estimated consumption much more than a mistake in the last digit. Reporting absolute reading error alongside exact match would quantify this effect when decimal positions are known.

## Ethical considerations

A meter photograph can expose account identifiers and details about a residence. The application processes photographs on the host computer and stores confirmed readings in the browser. The two demonstration photographs come from the published Dryad dataset [3]. Users should obtain permission before recording a meter and check the reading before using it for cost estimates. Actual bills can include fixed charges, taxes, and tiered rates that a single unit rate cannot represent.

## Conclusion

Fine-tuning improved complete digit recognition on both the consolidated validation crops and the separate Dryad test crops. The shared detector met the localization threshold in 99.52% of validation photographs, while 91.03% met the register coverage criterion. The application addresses this limitation by allowing users to correct the crop and verify the reading. A subsequent study should evaluate the complete pipeline on linked photographs from distinct meters and report separate results for LCDs and mechanical counters.

## Installation and model weights

The release pairs the shared YOLO11n detector with the best-overall PARSeq-Tiny reader. Both utilities use the shared detector. The static project page hosts the report and downloads. The Python application runs locally.

Download the [source archive](https://github.com/gabnash05/nasayao-csc173-repository/releases/download/watts-v4/watts-source.zip), [v4 model weights](https://github.com/gabnash05/nasayao-csc173-repository/releases/download/watts-v4/watts-v4-weights.zip), and [SHA-256 checksums](https://github.com/gabnash05/nasayao-csc173-repository/releases/download/watts-v4/SHA256SUMS.txt) into one folder. Install [uv](https://docs.astral.sh/uv/) and run the commands for your platform from that folder. The archives share a directory structure. Extract both into the same new folder so the application can locate its models.

### Linux and macOS

The Bash scripts target Linux and Apple silicon Macs. They use Python 3.12 and CPU inference. The source archive includes the compiled interface. Building the interface from source requires Node.js 22.12 or later and npm.

On Linux, verify the downloads with the following command.

```bash
sha256sum -c SHA256SUMS.txt
```

On macOS, use the system checksum utility.

```bash
shasum -a 256 -c SHA256SUMS.txt
```

After both archives pass verification, run the following commands on either system.

```bash
unzip watts-source.zip -d watts
unzip watts-v4-weights.zip -d watts
cd watts
bash showcase/setup.sh
bash showcase/start.sh
```

For subsequent launches, run `bash showcase/start.sh` from the extracted project folder.

### Windows

Install Node.js 22.12 or later with npm. In PowerShell, compare the two SHA-256 values with the checksum file before extraction.

```powershell
Get-FileHash watts-source.zip, watts-v4-weights.zip -Algorithm SHA256
Get-Content SHA256SUMS.txt
```

The following commands install the CPU build. For a compatible NVIDIA GPU, substitute `cu118` for `cpu` in the PyTorch index URL.

```powershell
Expand-Archive watts-source.zip -DestinationPath watts
Expand-Archive watts-v4-weights.zip -DestinationPath watts
Set-Location watts
uv sync --locked
uv venv --python 3.12 .local-data/training/detector-env
$det = '.local-data/training/detector-env/Scripts/python.exe'
uv pip install --python $det --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
uv pip install --python $det torch==2.7.1 torchvision==0.22.1 ultralytics==8.3.200 'timm>=1.0.15,<1.1'
.\showcase\start.ps1
```

### Running the application

Open [the local application](http://127.0.0.1:8765/) after startup. The source archive includes the PARSeq inference modules and configuration files at revision [1902db0](https://github.com/baudm/parseq/tree/1902db043c029a7e03a3818c616c06600af574be). The weights archive restores the detector input size and both checkpoints under `.local-data/v4/full-training/`. Training from scratch requires the original datasets and the preparation steps in the [project repository](https://github.com/gabnash05/watts-the-meter).

### Local Python setup

For a development checkout, see the [setup and source guide](docs/workflows.md#local-python-setup). The [v4 training workflow](src/v4/README.md) covers data preparation through validation. The [comparison notebook](src/validation/review-comparison.ipynb) explains how the shared validation set differs from the individual model evaluations. When older checkpoints are installed, check the active models in Settings. Select `v4/yolo11n-shared` and `v4/parseq-tiny` to match the release.

## References

1. Laroca, R., Araujo, A. B., Zanlorensi, L. A., de Almeida, E. C., & Menotti, D. (2020). [Towards image-based automatic meter reading in unconstrained scenarios: A robust and efficient approach](https://arxiv.org/abs/2009.10181).
2. Bautista, D., & Atienza, R. (2022). [Scene text recognition with permuted autoregressive sequence models](https://arxiv.org/abs/2207.06966).
3. Zhao, S., Gao, Y., Liu, F., Zhang, Y., & Li, J. (2026). [Data: A comprehensive dataset for word-wheel water meter reading under challenging conditions](https://doi.org/10.5061/dryad.7d7wm3860). Dryad.
4. Ultralytics. (2024). [YOLO11 model family](https://docs.ultralytics.com/models/yolo11/).
5. [YUVA-EB electricity meter dataset, version 1](https://data.mendeley.com/datasets/fnn44p4mj8/1). Mendeley Data.
6. PaddlePaddle. [PP-OCRv5 recognition model documentation](https://github.com/PaddlePaddle/PaddleOCR/tree/v3.3.2).
7. SIPL. [Electricity Meter, version 4](https://universe.roboflow.com/sipl/electricity-meter-lpx08/dataset/4). Roboflow Universe. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure 1 adds register outlines.
8. EMR. [EMR, version 3](https://universe.roboflow.com/emr-2fz0i/emr-9fvlf/dataset/3). Roboflow Universe.

## GitHub Pages

[Live project page](https://gabnash05.github.io/nasayao-csc173-repository/final-project/) · [Coursework repository](https://github.com/gabnash05/nasayao-csc173-repository/tree/main/final-project)
