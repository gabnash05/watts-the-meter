# Watt’s the Meter? · Computer vision defense guide

[Project report](../README.md) · [Training notebooks](../src/README.md) · [Shared comparison](../src/validation/review-comparison.ipynb) · [Run the app](../showcase/README.md)

## If you have one minute

> A meter photo can contain a serial number, a model number and the actual reading. I trained one model to find the register and another to read the digits in order. I crop from the original photo so the reader keeps fine detail. On 887 tight validation crops, fine-tuning improved exact recognition from 381 to 835 correct strings. On the smaller set of 47 verified photo–reading pairs, the v4 system got 34 correct from the full photo. The difference is why I show the predicted crop and let the user verify the digits before saving.

**The first follow-up to expect is “34 out of which 47?”** Only a subset of the photos could be reliably linked to exact transcriptions. The detector dataset and reader dataset have different labels. Never add their counts to claim a number of unique meters.

## Live demonstration

1. Start the app ahead of time using the [installation guide](../showcase/README.md). Wait for the models to load. Keep a local electricity photo and water photo available with permission to show them. Use the [report figures](../README.md#experiments-and-results) if a live capture fails.
2. Open Settings. For the release configuration, select `v4/yolo11n-shared` and `v4/parseq-tiny`. The development checkout can select the v3 electricity preset and route water photos separately when older weights exist. Check the active names before discussing results. [Selection logic](../showcase/library.py) · [Utility routing](../showcase/server.py)
3. Ask the audience to find the reading among the numbers on the photo. Show the box and original-resolution crop, then compare the predicted digits from left to right. Verify leading zeros and the decimal position separately.
4. In developer mode, show the detector and reader heatmaps. Switch the selected digit and describe what changes. The local sample picker depends on separately stored photos. The 48 samples checked on the development laptop came from validation, even though the control says **Test photos**.
5. Demonstrate a mistake. If an edge digit is cut off, adjust the crop and reread. If the crop is complete but one wheel is wrong, edit that digit. Distinguish the raw prediction from the verified value. The scores below use raw model outputs.
6. Open the [comparison notebook](../src/validation/review-comparison.ipynb), section 4. Keep the v4 overall column fixed and compare the mixed and shared detectors. Section 5 breaks the result down by utility.

## Which number answers which question?

| Question | Evidence | Meaning |
| --- | --- | --- |
| Can the shared detector locate the register? | 99.49% mAP@0.50 and 78.92% mAP@0.50–0.95 on 3,568 photos | Stricter overlap thresholds expose imperfect boundaries. |
| Did it retain most of the reference area? | 3,248/3,568 (91.03%) | Highest-scoring accepted box covers at least 95% of the reference. Seven photos had no detection at confidence 0.25. |
| Did fine-tuning help transcription? | 381/887 (42.95%) → 835/887 (94.14%) | Same tight validation crops, 454 additional exact strings. CER fell from 25.67% to 1.30%. |
| What did cropping change? | Full frame 8/47, annotated crop 40/47, predicted crop 34/47 | Same paired v4 validation photos and overall reader. The complete pipeline reached 72.34%. |
| How did versions compare on common examples? | Mixed YOLO + either v4 reader 36/46 (78.26%). Shared v4 YOLO + either v4 reader 33/46 (71.74%). | The cross-version audit applies additional exclusions. Each pairing saw the same 46 photos. |

[Reported metrics and figures](../README.md#experiments-and-results) · [V4 evaluation](../src/v4/4-validation/v4-09.ipynb) · [Cross-version audit](../src/validation/audit.py)

**Why can 94.14% and 72.34% both be correct?** The first score measures recognition on supplied crops. The second asks both models to work from photos and uses a different subset. For a fair comparison of crop sources, use 40/47 versus 34/47. That is a net difference of six correct readings. To identify exactly which examples changed, compare the individual predictions.

**Why does the comparison notebook say 649/688?** Its stricter common audit retained 3,238 detector photos, 688 labeled reader crops and 46 linked pairs. The overall v4 reader correctly read 649 annotated crops on that subset. The 887-crop evaluation belongs to the separate v4 experiment. Neither score is a final independent test of the v4 pipeline.

## Model and data decisions

### Why two models? Why not OCR on the whole frame?

Location and transcription require different supervision. A box says where the display is. A digit string says what it reads. Separate models let us use photos with boxes even when an exact reading is unavailable. On the paired examples, sending the whole frame to the same reader produced only 8 correct strings. The tradeoff is that a missed or badly clipped register can defeat a capable reader.

### Why use pretrained YOLO11n?

The task has one target class, the register. COCO initialization supplies learned visual features. Fine-tuning adapts the detector to meter displays and their boundaries. The nano model and small batch fit the 4 GiB GTX 1650 Ti. The full detector run updated the network with `freeze=0`. There is no matched from-scratch run here to quantify the benefit of detector pretraining.

A convolution applies shared filters across the image. A feature map records where a learned pattern responds. The detector combines features at different scales and predicts candidate boxes and scores. The application keeps one accepted box because it expects one intended reading. A photo of multiple meters can select the wrong device. Ask for one meter per photo.

[YOLO11 model family](https://docs.ultralytics.com/models/yolo11/) · [Detector training](../src/v4/3-training/train_detector.py)

### Why PARSeq-Tiny instead of one classifier per digit?

A rolling register can have different digit counts and uneven spacing. A sequence recognizer learns the ordered string without separate bounding boxes for every digit. A transformer encoder represents image patches. The decoder uses attention to use visual features and character context when predicting tokens. PARSeq trains with different character prediction orders. Here, the stock weights initialize both encoder and decoder before fine-tuning. A string retains `00123` exactly. Converting it to a number would lose the two leading zeros.

The earlier workflows include PaddleOCR and an RF-DETR Nano detector. Their training sets and budgets differ. The [shared comparison](../src/validation/review-comparison.ipynb) evaluates saved checkpoints. It cannot isolate the effect of architecture alone.

[PARSeq paper](https://arxiv.org/abs/2207.06966) · [Reader and image transforms](../src/v3/models.py) · [Fine-tuning code](../src/v4/3-training/train_reader.py)

### How were labels and splits prepared?

- The detector uses 30,917 training photos. The reader uses 7,275 training readings. Dryad supplies 29,249 detector photos and 7,154 reader examples. Report utility-specific results because water dominates the pooled data.
- The workflow converts masks or annotations to register boxes, checks orientation and geometry, and retains exact transcription strings. Russian numeric readings stay outside exact-string training because they cannot establish visible leading zeros.
- The preparation audit checks duplicate pixels and known split conflicts. The shared comparison also excludes linked training examples and reviewed meter groups across versions. Unknown meter identities, unresolved Dryad links and incomplete historical training records limit independence claims.
- The earlier Dryad-only experiment used an official held-out test split. Keep that experiment separate from v4 validation and the cross-version comparison.

**Board example.** On a 200 × 100 image, the corners (50, 40) and (150, 60) give center (100, 50), width 100 and height 20. The one-class YOLO label is `0 0.5 0.5 0.5 0.2`. Normalize horizontal values by width and vertical values by height.

[Consolidation](../src/v4/2-data-cleaning/v4-04.ipynb) · [Data audit](../src/v4/2-data-cleaning/v4-05.ipynb) · [Dataset sources and terms](../README.md#references)

### Why widen the crops? Did it actually help?

Tight training crops can differ from the detector’s imperfect crops. The preparation code tries to add up to 25% of register width on each side along the reading axis, reducing margins where the source photo runs out. It checks candidate alignment and split agreement. The extra pixels come from the original photo.

Of 7,275 training readings, 1,780 had alternate views. The sampler alternated tight and wide views across epochs while drawing each reading once per epoch. A paired reading therefore did not get twice the training weight.

**The effect is unresolved.** Both v4 checkpoints came from the same alternating-view run. They tied on exact full-photo readings. To measure the effect, train a tight-only control and an alternating-view model with the same initialization, training IDs, update budget and evaluation photos. Repeat with several seeds and compare paired errors by utility.

[Widening example](../src/v4/1-data-preparation/v4-03.ipynb) · [View selection and checkpoint example](../src/v4/3-training/v4-08.ipynb)

## Training questions

| Setting | Shared detector | Digit reader |
| --- | --- | --- |
| Input | 512 px training size | 32 × 128 RGB, bicubic resize, channels normalized with mean and standard deviation 0.5 |
| Optimizer | AdamW, initial LR 0.001, weight decay 0.0005 | AdamW, effective peak LR 0.00005 |
| Schedule | One warmup epoch, cosine decay toward 5% of initial LR | OneCycle with 7.5% warmup |
| Memory | Batch 4, nominal batch 16, FP32 | Batch 4, accumulate two batches, mixed FP16, gradient clipping at 20 |
| Epochs | 20 completed, patience 6 | Up to 20, stopped after 16, patience 4 |
| Selection | Native validation fitness, `best.pt` | Overall exact match at epoch 7 and balanced wide exact match at epoch 12 |
| Repeatability | Seed 173, deterministic settings | Seed 173, deterministic settings |

[Training configuration](../src/v4/3-training/README.md) · [Detector walkthrough](../src/v4/3-training/v4-07.ipynb) · [Reader walkthrough](../src/v4/3-training/v4-08.ipynb)

**What happens during one training step?** A forward pass produces predictions. The loss measures disagreement with labels. Backpropagation computes gradients of the loss with respect to trainable weights. AdamW uses those gradients and running estimates of their moments to update weights, with decoupled weight decay. Validation measures performance without updating weights.

**What losses were used?** The detector logs box loss, classification loss and distribution focal loss. They supervise box alignment, class scores and distributions over distances to the box edges. The reader uses token cross-entropy with padding ignored. An entire string can fail exact match after one incorrect token even when average token loss is low.

**Why does 0.0016 appear in the reader code?** The trainer compensates for PARSeq’s internal learning-rate scaling. On one GPU, `0.0016 × (4 × 2) / 256 = 0.00005`. Batch 4 with two accumulated batches gives eight examples per full optimizer update. Accumulation reduces peak memory. [Pinned PARSeq optimizer](https://github.com/baudm/parseq/blob/1902db043c029a7e03a3818c616c06600af574be/strhub/models/base.py)

**What augmentation was used?** Detector training allowed rotations up to 5°, translation 0.05, scale variation 0.15 and mild color changes. Flips, mosaic and mixup were disabled. Mirroring can reverse digit shapes and order. The full reader run used resizing, normalization and the alternating views described above. The trial configurations included additional options.

**How did you tune the settings?** The [recipe screen](../src/v4/3-training/v4-06.ipynb) defined 20 candidates per model. It varied learning rates, detector size and freezing, and reader settings. The small runs used 30 items in eight batches with a 60-second training limit. Completed detector trials passed 0/40 crops under the joint overlap and coverage rule. There was no recorded reader trial result. The full runs used starting settings informed by previous experiments. The sweep did not identify an optimum.

**How did you check overfitting?** Reader training loss fell from about 0.0125 at epoch 7 to 0.0011 at epoch 16. Pooled validation exact match fell from 93.36% to 92.40%. This is a warning that lower training loss stopped translating into better validation results. The training callback saved earlier winners and stopped after neither metric improved for four epochs.

**Why save two reader checkpoints?** The overall score pools 887 tight and 47 wide views, giving 934 observations. The wide score averages electricity and water wide-view accuracies equally. Epoch 12 reached 82.78% on that balanced measure. Epoch 7’s 93.36% pooled score and 94.14% tight-only score describe different denominators. The release uses the overall checkpoint.

## Evaluation and likely follow-ups

**What is IoU? Why also measure coverage?** IoU divides intersection area by union area. Register coverage divides the same intersection by the reference area. A box covering only 90 of 100 reference pixels with no extra area has 0.90 IoU and 90% coverage. It passes IoU 0.50 and fails 95% coverage. The missing strip could contain the first digit. An oversized box can have perfect coverage and admit unrelated text.

**What do precision, recall and AP mean?** Precision asks how many detections are correct. Recall asks how many reference objects were found. Sweeping the confidence threshold traces a precision–recall curve. Average precision summarizes that curve for an overlap threshold. With one class, mAP@0.50 is its AP at IoU 0.50. The stricter metric averages over ten IoU thresholds from 0.50 to 0.95. A high AP does not guarantee a correct digit string.

**What is CER?** Add the minimum insertions, deletions and substitutions needed to correct predictions and divide by the total reference characters. If `00123` becomes `0123`, one deletion gives 20% CER for that example and zero exact matches. For billing, one wrong leading digit can matter much more than one wrong trailing digit. Always verify units and decimal placement.

**Why use the v4 shared detector if mixed YOLO scored higher?** The shared detector offers a single configuration for both utilities and had the strongest coverage on the larger common photo set. With the overall reader, mixed YOLO got 23/26 electricity and 13/20 water readings right. Shared YOLO got 20/26 and 13/20. The three-reading net difference came from electricity. One example changes the combined score by 2.17 percentage points. A larger independent comparison would help decide which pairing to deploy.

**Can a confidence of 0.95 be wrong?** Yes. PARSeq combines decoded token probabilities using a geometric mean. That is a model score. To claim 95% reliability, group predictions by score on independent data and check the observed exact-match rate in each group. Measure again after changing lighting, camera or meter type. [Inference worker](../showcase/worker.py)

**What do the heatmaps show?** The detector uses spatial gradients of the matched candidate score multiplied by feature activations, a HiResCAM-style calculation. The reader uses absolute input gradients of predicted token log probabilities, for a chosen digit or the sequence. These visualize local sensitivity. They do not certify correctness or prove which pixels caused the decision. Try covering part of the display and checking whether the prediction changes. [Implementation](../showcase/explain.py) · [HiResCAM paper](https://arxiv.org/abs/2011.08891)

**Where does reinforcement learning fit?** This project uses supervised examples with known boxes and strings. A user correction updates a saved reading. It does not update model weights. A possible separate research task is a camera assistant choosing whether to request another angle, balancing correct recognition against the cost of extra captures. It would need actions, sequential observations, a reward and a baseline. No such policy was trained.

**What could go wrong in actual use?** Glare can erase strokes, a tilted register can clip a digit, a rolling wheel can sit between values and a serial number can look like a reading. Inspect the box first, then the crop, then the string. Request another photo if the display is genuinely ambiguous. Avoid storing or showing addresses, account numbers or identifiable household photos without permission.

## Where to point when asked for proof

| Request | Open here | Find |
| --- | --- | --- |
| Show the actual learning settings | [Detector](../src/v4/3-training/train_detector.py) and [reader](../src/v4/3-training/train_reader.py) | `YOLO(str(STOCK_YOLO)).train`, `configured_lr`, `pl.Trainer` |
| Show the wide crops used during training | [Crop export](../src/v4/1-data-preparation/step_03_export_wider_crops.py) and [reader](../src/v4/3-training/train_reader.py) | `wider_strip`, `first_wide`, `view_for` and `Crops.__getitem__` |
| Explain early stopping | [Reader](../src/v4/3-training/train_reader.py) | `validation_summary`, `update_bests` and `on_train_epoch_end` |
| Show a detector miss in scoring | [Full-photo scoring](../src/validation/compare.py) | `pipeline_predictions` and [`reading_record`](../src/v4/4-validation/evaluate.py) |
| Explain why overlap can inflate results | [Shared audit](../src/validation/audit.py) | `pixel_exposure` and `reachable` |
| Show reproducible results without retraining | [Validation walkthrough](../src/v4/4-validation/v4-09.ipynb) and [comparison](../src/validation/review-comparison.ipynb) | Saved tables and read-only checks |

For the local development machine, these PowerShell commands check the inventories and completed v4 run without fitting new models. Run them from the project root. They need the local data, checkpoints and Python environments described in the [setup guide](workflows.md).

```powershell
$python = '.local-data/training/detector-env/Scripts/python.exe'
& $python -B src/v4/3-training/train_detector.py --check-data
& $python -B src/v4/3-training/train_reader.py --check-data
& $python -B src/v4/4-validation/validate.py check
```
