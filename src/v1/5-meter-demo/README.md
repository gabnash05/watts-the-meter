# Meter reader demo

This local demo uses the checkpoints selected in validation. YOLO11n finds the highest-scoring reading window at the validation confidence cutoff. The fine-tuned PaddleOCR recognizer reads the crop at the original photo resolution. The photo overlay shows the exact crop boundaries sent to the reader.

## Upload a photo

From the repository root on Windows, use the existing project environment.

```powershell
.\.venv\Scripts\python.exe src/v1/5-meter-demo/app.py
```

Open [the local upload page](http://127.0.0.1:8765), select a full meter photo, and click **Read meter**. Upload a still JPEG, PNG, or WebP up to 20 MiB and 50 megapixels. Stop the app with **Ctrl+C**. Photos and crops are processed locally. The pipeline deletes its temporary copies at the end of each request.

For VS Code or Jupyter, open [meter-demo.ipynb](meter-demo.ipynb) with the root `.venv` kernel. Run the **Choose a photo** cell to display the **Choose photo** button. Select a file and run the **Inspect the reading and crop** cell. If the button does not render, set `IMAGE_PATH` in the notebook or use the local upload page. If your environment predates the upload button, run `uv sync --locked` with the project cache from the [setup guide](../../../README.md#local-python-setup), then restart the notebook kernel. Save phone photos as JPEG or PNG if your photo uses HEIC.

The app and notebook call the same inference script, which can also return JSON from a terminal.

```powershell
.\.venv\Scripts\python.exe src/v1/5-meter-demo/predict_meter.py 'E:\path\to\meter.jpg' --decimals 1
```

The demo expects the two GPU environments from [training](../3-training/README.md) and the checkpoint decisions in `.local-data/validation/reference/`. To use a different completed validation run, give the app or script its directory via `--review`, or change `REVIEW_DIRECTORY` in the notebook. Each prediction starts each GPU environment in turn and includes model startup in the reported time.

## Readings and decimal places

- **Unspecified** displays the digit string as recognized, including leading zeros.
- Choose **1** for a meter known to have one fractional digit. For example, `00345` displays as `0034.5` while the raw digits stay `00345`. Use **0** for a verified whole-number display, or **2** or **3** when appropriate.
- The recognition labels contain digits only. A decimal selection applies your formatting rule to those digits. Leave it unspecified if the point is ambiguous or the photo has a separate or unreadable fractional wheel.
- The detector and reader scores are separate values between 0 and 1. They have no calibration as probabilities that the final reading is correct. Compare the result with the meter.

## Test your own photos

For a misread or a photo with multiple meters, first run automatic detection. Then open **Choose the reading window manually**, drag a box around the digits on your intended meter, and click **Read selected window**. The result compares both OCR strings from that photo. Use **Expected digits** to flag length mismatches for a known display. Check the individual digits against the photo even when the length matches.

Try your LCD and rolling meters at typical distances and angles, including some difficult lighting. Record the verified digits and decimal position, the prediction, and whether the crop contains the whole display. A missing or clipped display points to localization. Wrong digits in a complete crop point to recognition. Correct digits with a misplaced decimal point to the meter-format rule. Keep the elapsed time if the wait affects usability. Use those observations to choose optimizations after the trial.
