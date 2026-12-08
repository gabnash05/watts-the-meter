# V4 full-dataset training

The small recipe sweep measured runtime, but the completed detector trials all scored 0/40 on the register-crop criterion and no reader result was recorded. The settings below are starting configurations based on the previous successful runs and the full dataset. Use the resulting validation scores to decide what to keep.

## Run from the repository root

```powershell
$python = '.local-data/training/detector-env/Scripts/python.exe'
& $python -B src-v4/3-training/train_detector.py
& $python -B src-v4/3-training/train_reader.py
```

Run the models sequentially on the GTX 1650 Ti. Add --check-data to print counts without preparing images or starting the model. The detector also accepts --prepare-only to build its YOLO input folder without fitting. The training scripts have no one-minute cutoff.

## Shared register detector

| Setting | Starting configuration |
| --- | --- |
| Model | Stock COCO-pretrained YOLO11n adapted to one register class |
| Data | All 30,917 consolidated training photos and 3,568 validation photos from YUVA EB, SIPL, EMR, Dryad and the Russian dataset |
| Image size and memory | 512 pixels, batch 4, FP32, nominal batch 16 for gradient accumulation |
| Optimizer and schedule | AdamW at 0.001, weight decay 0.0005, one warmup epoch and cosine decay to 5% of the initial rate |
| Trainable layers | Whole network |
| Duration | Up to 20 epochs, early stopping after six epochs without improvement in native validation fitness |
| Augmentation | Mild color, angle, translation and scale changes. Flips, mosaic and mixup are disabled. |

The previous YOLO11n runs used AdamW at 0.001 and batch 4. The water detector used 512 pixels. The full run keeps that starting point and gives the newly adapted head multiple passes over the data. It uses all sources each epoch, so Dryad contributes most examples. Check crop coverage, excess width and detection misses by utility and source before replacing either existing detector. The YOLO checkpoint uses pooled validation fitness for selection. [Ultralytics training arguments](https://docs.ultralytics.com/modes/train/)

The detector caches a manifest-keyed YOLO dataset locally. It links photos that already match the annotation orientation and materializes the others without resizing the source. The run writes its native checkpoints under .local-data/v4/full-training/detector/weights/. After an interruption, --resume uses last.pt and verifies that the original data, starting weights and settings still match.

## PARSeq-Tiny digit reader

| Setting | Starting configuration |
| --- | --- |
| Model | Stock pretrained PARSeq-Tiny. Encoder and decoder train together. |
| Data | All 7,275 training readings from Dryad, YUVA EB and SIPL. The 887 validation readings supply 934 views. |
| View policy | One draw per reading per epoch. The 1,780 paired readings alternate tight and wide views. Other readings always use the tight view. |
| Input and memory | Original 32 × 128 PARSeq input, batch 4, two accumulated batches, FP16 mixed precision |
| Optimizer and schedule | PARSeq AdamW and OneCycle, effective peak LR of 0.00005, 7.5% warmup, gradient clipping at 20 |
| Duration | Four epochs, giving each paired reading two uses of each view |

The previous tuned reader used batch 4, two accumulation steps and a configured rate of 0.0016. PARSeq scales that rate to an effective peak of 0.00005 on this GPU. The current run uses the same effective rate and the existing tokenizer, so leading zeros stay in the exact-match target. Russian numeric values remain in the audit inventory because exact visible wheel strings are unavailable. [PARSeq training implementation](https://github.com/baudm/parseq/blob/main/train.py)

The reader scores stock weights once and evaluates every epoch on all tight and wide validation views. It saves best.pt when a candidate preserves stock tight-crop exact counts in both utilities and leads on utility-balanced wide exact match, then wide character error rate. If no epoch qualifies, the run still saves validation reports and last.ckpt. Outputs are under .local-data/v4/full-training/reader/. An interrupted run can use --resume with the original settings.

For the deployment decision, compare the selected reader with the existing tuned v3 reader and the shared detector with both v3 presets. Use the same held-out examples and the actual detector crop path. Neither training script uses the test split for fitting or checkpoint selection.
