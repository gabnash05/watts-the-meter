# Train the meter models

Run the commands you choose from the repository root in PowerShell. Open [the training notebook](review-training.ipynb) to inspect an existing run. The scripts read the three reviewed datasets in .local-data/prepared-clean. They keep the source images and splits intact. Environments, third-party source, weights, generated inputs, logs, and checkpoints live under .local-data/training on E:.

## Set up the GPU runtimes

The local GTX 1650 Ti has 4 GB of VRAM. The CUDA 11.8 wheels target the installed Windows driver. Use separate Python 3.12 environments for PyTorch and PaddlePaddle so their dependencies stay isolated.

```powershell
$base = Join-Path (Get-Location) '.local-data/training'
New-Item -Force -ItemType Directory -Path $base, "$base/tmp", "$base/uv-cache", "$base/assets" | Out-Null
$env:UV_CACHE_DIR = "$base/uv-cache"
$env:TEMP = "$base/tmp"
$env:TMP = "$base/tmp"
$env:UV_HTTP_TIMEOUT = '180'

uv venv --python 3.12 "$base/detector-env"
$det = "$base/detector-env/Scripts/python.exe"
uv pip install --python $det --index https://download.pytorch.org/whl/cu118 'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118'
uv pip install --python $det 'ultralytics==8.3.200'

uv venv --python 3.12 "$base/reader-env"
$rec = "$base/reader-env/Scripts/python.exe"
uv pip install --python $rec --index https://www.paddlepaddle.org.cn/packages/stable/cu118/ --index-strategy unsafe-best-match 'paddlepaddle-gpu==3.2.2'
uv pip install --python $rec 'paddleocr==3.3.2' 'numpy==1.26.4' 'opencv-python-headless==4.10.0.84' lmdb rapidfuzz scikit-image cython 'albumentations==1.4.24'

curl.exe -fL --retry 2 -o "$base/assets/yolo11n.pt" https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
curl.exe -fL --retry 2 -o "$base/assets/en_PP-OCRv5_mobile_rec_pretrained.pdparams" 'https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/en_PP-OCRv5_mobile_rec_pretrained.pdparams?download=watts'
curl.exe -fL --retry 2 -o "$base/assets/PaddleOCR-3.3.2.zip" https://codeload.github.com/PaddlePaddle/PaddleOCR/zip/refs/tags/v3.3.2
.\.venv\Scripts\python.exe -m zipfile -e "$base/assets/PaddleOCR-3.3.2.zip" "$base/assets"
```

## Prepare inputs and run your own training

Use the root project Python to export the training inputs if they are missing. The input export writes YOLO labels and a reader training list with 121 electricity crops and 363 Dryad crops. A new run directory keeps your checkpoints and plots separate from the saved reference training runs.

```powershell
$env:WATTS_TRAINING_RUNS = Join-Path $base 'my-run'
if (-not (Test-Path -LiteralPath "$base/inputs/summary.json")) {
    .\.venv\Scripts\python.exe src-v1/3-training/prepare_inputs.py
}
& $det src-v1/3-training/train_detector.py probe
& $rec src-v1/3-training/train_reader.py probe
& $det src-v1/3-training/train_detector.py smoke
& $rec src-v1/3-training/train_reader.py smoke
```

The detector smoke test starts at 640 px and batch 2, then probes batch 4 when the first run passes. The reader smoke uses 24 training crops. Run the full jobs sequentially after the smoke tests pass.

```powershell
& $det src-v1/3-training/train_detector.py train
& $rec src-v1/3-training/train_reader.py train
```

The trainers use their validation splits for checkpoint selection during fitting. PaddleOCR's pinned Windows loader skips its final validation batch, so the trainer appends a disposable batch and scores all 26 real crops. The separate [validation stage](../4-validation/README.md) runs model comparisons and the held-out benchmark.

Both the notebook and the training scripts read the run directory set by WATTS_TRAINING_RUNS. If the notebook kernel was launched before you set that variable, set RUNS in its setup cell. The default shows the reference runs executed by Codex. Run the same scripts in your own directory to generate your training evidence.

[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) · [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) · [PaddlePaddle Windows setup](https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/windows-pip_en.html) · [PaddleOCR recognition](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html)
