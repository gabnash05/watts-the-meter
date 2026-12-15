# Watt’s the Meter? showcase

Extract the matching source and v4 weights archives into one directory. Run these commands from that directory. The downloadable application uses the shared detector and the best-overall reader. The training workflows have separate GPU requirements.

### Linux and macOS

Install uv. The Bash scripts use Python 3.12 and CPU inference on Linux and Apple silicon Macs. The source ZIP includes the compiled interface. A checkout without the compiled interface also needs Node.js 22.12 or later and npm.

```bash
bash showcase/setup.sh
bash showcase/start.sh
```

Run setup once. For later launches, use `bash showcase/start.sh`. The launcher accepts the Python server options, including `--port 8765`, `--bind 0.0.0.0`, `--cert` and `--key`.

### Windows

Install uv, Node.js 22.12 or later, and npm. In a fresh installation, prepare the CPU runtime in PowerShell. For a compatible NVIDIA GPU, replace `cpu` in the PyTorch index URL with `cu118`.

```powershell
uv sync --locked
uv venv --python 3.12 .local-data/training/detector-env
$det = '.local-data/training/detector-env/Scripts/python.exe'
uv pip install --python $det --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
uv pip install --python $det torch==2.7.1 torchvision==0.22.1 ultralytics==8.3.200 'timm>=1.0.15,<1.1'
```

Start the application in PowerShell.

```powershell
.\showcase\start.ps1
```

### Browser access

Open http://127.0.0.1:8765. For a phone on the same trusted Wi-Fi, use `bash showcase/start.sh --bind 0.0.0.0` on Linux or macOS. On Windows, run the following command.

```powershell
.\showcase\start.ps1 -Bind 0.0.0.0
```

Open the laptop’s LAN address on port 8765. On phones, **Take photo** opens the device’s capture picker and **Upload photo** opens the gallery. This works on a plain LAN URL. Desktop live camera preview needs localhost or HTTPS. The server accepts JPEG, PNG, and WebP photos up to 20 MiB.

## Live scan

At localhost or a trusted HTTPS address, **Live scan** opens the camera and checks one frame at a time. An amber label shows the digits above the register box, moving below when there is no space above. The label and box turn green with a checkmark once the digits stabilize. The camera sends a JPEG up to 1280 pixels on the long edge. Live scan waits 50 ms after each successful response before capturing another frame, keeping one request in flight. Review builds the crop locally from the selected frame. Two consecutive matching reads show **Reading stable**. The camera keeps running until you select **Review reading**. Review uses the exact frame that produced the displayed prediction. Preview frames are not added to the server photo cache.

The PARSeq reader defaults to CPU. On a CUDA-enabled installation with enough free GPU memory, set `$env:METER_PARSEQ_DEVICE = 'cuda'` in PowerShell before starting the server to run both stages on the GPU. Set it to `'cpu'` before starting if GPU memory is limited.

For a phone on the laptop hotspot, use a PEM certificate and private key matching the hotspot address or hostname, and trusted by the phone:

```powershell
.\showcase\start.ps1 -Bind 192.168.137.1 -Cert <certificate.pem> -Key <private-key.pem>
```

Open the corresponding HTTPS URL on port 8765. The HTTP version still supports native photo capture and upload.

## Dev mode and confidence

Turn on **Dev mode** in Settings to show the Reader heatmap below the crop preview and the Detector heatmap below the crop editor. YOLO uses HiResCAM for the original register detection. The detector heatmap outlines that box and includes an overlay opacity control. PARSeq-Tiny maps input sensitivity for the whole reading or a digit chosen from the heatmap menu. The older OCR readers use occlusion maps. Each map uses its own color scale. After rereading an adjusted crop, generate a new reader map for that crop. Heatmaps are available in Review after live capture.

**Model confidence** expands to show available digit scores. They describe the model output and are not calibrated probabilities of a correct meter reading. Hand-edited digits have no model score. The older readers can provide an overall score without individual digit scores.

## Use the showcase

1. Take or upload a meter photo. **Review reading** opens with the original photo ready to edit. Drag the box, a corner, or an edge. Pinch or Ctrl+scroll to zoom and drag outside the box to pan. Keyboard users can focus a handle and use the arrows (Shift moves ten pixels). Releasing a changed crop starts a reread after 500 ms. **Refresh reading** retries immediately. Compare the last read crop with the digit wheels, use their upper and lower buttons to correct a digit, and slide the decimal into place. **Type reading** supports direct entry. A new suggestion after a manual correction requires your choice.
2. **Save reading** to a house or save it unlinked. Add a first house using the **Save to** selector.
3. **Bill forecast** tracks each house and utility separately. Save a scan, or use **Add reading** to enter a dated meter value from an earlier bill. One dated reading gives one chart point. **Billing settings** sets a recurring monthly closing day and an optional unit rate. With two different reading dates the tracker can estimate usage over the next full billing cycle and multiply it by the rate for the estimated charge. Use **Previous records** to check and correct entries. Unlinked scans can be assigned to a house here.

Readings and cycle details are stored in this browser for this origin. Phones and laptops have separate records. The Python server keeps recent uploads in memory for crop and utility changes.

## Development

- The React screens and shared TypeScript components are in src/. Visual tokens and controls come from mobile/design/Watts-The-Meter-Design-System.zip.
- Run npm ci and npm run build inside showcase/ to check types and build dist/. The Python server serves that bundle and the API from one origin. For frontend development, run npm run dev while the Python server listens on port 8765.
- **Settings** lists available checkpoints. With **Dev mode** on, **Test photos** below **Upload photo** lists the local full-photo benchmark images and supplemental rolling electricity examples in `samples-2/`. The SIPL validation photos include rolling counters. The picker labels rolling and LCD electricity samples and loads the matching meter type. The v3 workflow uses the electricity detector with PARSeq-Tiny and loads the water detector when first requested. Models remain resident between requests. Crop refresh uses original-resolution pixels and skips detection.
- Rebuild the interface with Node.js 22.12 or later after editing frontend sources.


## Electricity forecast method

The estimate uses the average daily change by default. With at least eight distinct reading dates across at least 90 days, it also fits a slope to cumulative readings against elapsed days. Each historical check predicts the next reading from the last known value using only earlier records. Checks use gaps between half and one and a half times the target billing-cycle length. Regression is used when it wins a majority of at least three checks and lowers the mean absolute error by at least 5%. Forecast shows which method it used. Water forecasts use the daily average.

## Local model storage

Choose these independently in **Settings**, then select **Apply models**.

| Option | Checkpoint |
| --- | --- |
| v4/yolo11n-shared | .local-data/v4/full-training/detector/weights/best.pt |
| v4/parseq-tiny | .local-data/v4/full-training/reader-20epoch/best-overall.pt |
| v4/parseq-tiny-wide | .local-data/v4/full-training/reader-20epoch/best-wide.pt |

The shared v4 detector handles both electricity and water when selected. The v4 reader uses the existing PARSeq-Tiny runtime in .local-data/v3. The app starts with the v3 electricity detector and the v4 overall reader when available. The model catalog reads the original training outputs directly. Keep them under .local-data so checkpoints, reports, and dataset artifacts stay out of Git. Recipe trial and resume checkpoints do not appear as v4 showcase options.

## Photo transport

File uploads keep a browser object URL for immediate preview and request `/api/read?preview=local`. The service retains the original for crop edits using the returned photo ID. Samples continue to receive server previews.

To benchmark two smaller requests on a phone, open the showcase with `?upload=split` before the hash. The browser sends a detector JPEG with a maximum edge of 1,600 pixels to `/api/detect` and a full-detail PNG crop to `/api/recognize`. A manual crop sends only the PNG. Browser encoding failures fall back to the full upload. The default remains a single upload pending measurements on the demo phone.

Inspect `Server-Timing` on each POST and `meter-selection-to-review` in browser Performance entries. The latter includes two animation frames after switching to review.

### Measured on the demo laptop

Headless Chrome used a 390 by 844 touch viewport, the GTX 1650 Ti detector and the CPU PARSeq reader. The table measures file selection through review rendering for three YUVA validation photos (72,312, 775,104 and 1,235,448 bytes), repeated three times per transport and network condition. The simulated link used 5 Mbps upload, 10 Mbps download and 40 ms latency. These desktop measurements include browser image processing. The nearest-rank p95 is the slowest of nine reads in each row.

| Connection | Transport | Median | p95 |
| --- | --- | ---: | ---: |
| Loopback | Original file | 293 ms | 573 ms |
| Loopback | Detector frame + crop | 340 ms | 458 ms |
| Simulated link | Original file | 1,552 ms | 2,341 ms |
| Simulated link | Detector frame + crop | 1,509 ms | 1,643 ms |

On the simulated link, splitting the largest file reduced upload bytes from 1,235,448 to 685,080 and median review time from 2,326 to 1,509 ms. Splitting the smallest file increased upload bytes from 72,312 to 434,903 and median time from 351 to 1,028 ms. The lossless register crop can exceed the original compressed file. A physical phone and Wi-Fi trial is still needed to choose an automatic threshold.

Both transports returned identical strings on the same 26 labeled electricity validation photos, with 23 exact reads. Median browser crop/frame encoding time was 70 ms across those split runs. On one electricity photo, suppressing the redundant original preview reduced the response body from 144,697 to 57,317 bytes. On one water sample it fell from 55,195 to 4,045 bytes.

Model startup took 23.5 s. The first request using the water detector took 4.85 s. Four subsequent localhost requests on the same water image had a median of 83 ms, versus 263 ms on the large electricity image. Six cached crop requests per utility had medians of 51 ms for water and 180 ms for electricity. These request timings exclude browser rendering. The water sample measures latency only.
