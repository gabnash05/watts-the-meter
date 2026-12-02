"""Smoke-test and fine-tune the English PP-OCRv5 mobile recognizer."""

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from prepare_inputs import RUNS, SEED, TRAINING, dump, load_json

ASSETS = TRAINING / "assets"
UPSTREAM = ASSETS / "PaddleOCR-3.3.2"
OFFICIAL_CONFIG = UPSTREAM / "configs/rec/PP-OCRv5/multi_language/en_PP-OCRv5_mobile_rec.yaml"
NAME = "en_PP-OCRv5_mobile_rec"
PRETRAINED = ASSETS / f"{NAME}_pretrained.pdparams"
INPUTS = TRAINING / "inputs"
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PADDLE_HOME", str(TRAINING / "paddle-cache"))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(TRAINING / "paddlex-cache"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HOME", str(TRAINING / "hf-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(TRAINING / "matplotlib"))

import paddle
import yaml


def gpu_probe():
    if not paddle.device.is_compiled_with_cuda() or not paddle.device.cuda.device_count():
        raise RuntimeError("The reader requires a working PaddlePaddle CUDA installation.")
    paddle.set_device("gpu:0")
    probe = paddle.arange(8).square().sum().item()
    assert probe == 140
    return {
        "paddle": paddle.__version__, "cuda": paddle.version.cuda(),
        "device": paddle.device.cuda.get_device_name(0), "probe": probe,
    }


def training_config(data, run, epochs, batch, pretrained, pad_validation=True):
    config = yaml.safe_load(OFFICIAL_CONFIG.read_text(encoding="utf-8"))
    batches = (len((data / "train.txt").read_text(encoding="utf-8").splitlines()) + batch - 1) // batch
    # PaddleOCR v3.3.2 skips the final loader batch on Windows.
    evaluation_interval = max(1, batches - int(sys.platform == "win32"))
    config["Global"].update(
        use_gpu=True, distributed=False, seed=SEED, epoch_num=epochs, print_batch_step=5 if epochs == 1 else 20,
        pretrained_model=str(pretrained), save_model_dir=str(run), save_epoch_step=10,
        eval_batch_step=[0, evaluation_interval], save_inference_dir=str(run / "inference"),
    )
    config["Optimizer"]["lr"].update(learning_rate=.0002, warmup_epoch=0 if epochs == 1 else 2)
    config["Train"]["dataset"].update(data_dir=str(data), label_file_list=[str(data / "train.txt")])
    # Whole register strings remain intact during training.
    config["Train"]["dataset"]["transforms"] = [
        transform for transform in config["Train"]["dataset"]["transforms"] if "RecConAug" not in transform
    ]
    config["Train"]["sampler"].update(first_bs=batch, fix_bs=True, scales=[[320, 48]])
    config["Train"]["loader"].update(batch_size_per_card=batch, num_workers=0, drop_last=False)
    validation = data / "val.txt"
    eval_batch = batch
    if sys.platform == "win32" and pad_validation:
        # The pinned Windows PaddleOCR trainer never scores its final loader batch.
        # Align the real rows to a complete batch and append a disposable batch.
        rows = validation.read_text(encoding="utf-8").splitlines()
        if not rows:
            raise ValueError("Reader validation needs at least one labeled crop.")
        eval_batch = math.gcd(batch, len(rows))
        validation = run / "windows-val-with-disposable-batch.txt"
        validation.write_text("\n".join(rows + rows[:eval_batch]) + "\n",
                              encoding="utf-8", newline="\n")
    config["Eval"]["dataset"].update(data_dir=str(data), label_file_list=[str(validation)])
    config["Eval"]["loader"].update(batch_size_per_card=eval_batch, num_workers=0, shuffle=False)
    return config


def save_config(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def run_upstream(tool, config, log):
    with log.open("w", encoding="utf-8") as handle, subprocess.Popen(
        [sys.executable, "-u", str(UPSTREAM / "tools" / tool), "-c", str(config)],
        cwd=UPSTREAM, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
    ) as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
            handle.write(line)
            handle.flush()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"PaddleOCR {tool} failed with code {code}. See {log}.")


def export_inference(data, run, weights):
    run.mkdir(parents=True, exist_ok=True)
    inference = run / "inference"
    if (inference / "inference.pdiparams").is_file():
        return inference
    config = run / "export.yml"
    save_config(config, training_config(data, run, 1, 2, weights, pad_validation=False))
    run_upstream("export_model.py", config, run / "export.log")
    if not (inference / "inference.pdiparams").is_file():
        raise RuntimeError(f"Export produced no Paddle inference checkpoint in {inference}")
    return inference


def train(stage, data, epochs, batch):
    run = RUNS / stage
    log = run / "train.log"
    latest = run / "latest.pdparams"
    if run.exists():
        if epochs != 1 or not latest.is_file() or not log.is_file():
            raise FileExistsError(f"Run already exists: {run}")
    else:
        run.mkdir(parents=True)
        config = run / "config.yml"
        save_config(config, training_config(data, run, epochs, batch, PRETRAINED))
        run_upstream("train.py", config, log)
    contents = log.read_text(encoding="utf-8")
    losses = re.findall(r"\bloss:\s*([+\-\w.]+)", contents)
    if not losses or any(not math.isfinite(float(value)) for value in losses):
        raise RuntimeError(f"Reader loss was missing or non-finite. See {log}.")
    if "load pretrain successful" not in contents:
        raise RuntimeError(f"Pretrained reader load was not confirmed. See {log}.")
    if any(message in contents for message in ("not in model", "not matched with loaded params")):
        raise RuntimeError(f"Pretrained reader parameters did not match the official configuration. See {log}.")
    checkpoint = run / "best_accuracy.pdparams"
    if not checkpoint.is_file() and epochs == 1:
        # Score the last smoke checkpoint directly on the small validation set.
        checkpoint = latest
    if not checkpoint.is_file():
        raise RuntimeError(f"No validation-selected checkpoint: {checkpoint}")
    inference = export_inference(data, run, checkpoint)
    dump(run / "run-summary.json", {**gpu_probe(), "checkpoint": str(checkpoint), "inference": str(inference),
                                   "epochs": epochs, "batch": batch, "loss_logs": len(losses),
                                   "validation_cases": len((data / "val.txt").read_text(encoding="utf-8").splitlines())})
    return inference


def get_reader(inference):
    # Use the recognizer from the same PaddleOCR release that exports the weights.
    import cv2
    import numpy as np

    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from tools.infer.predict_rec import TextRecognizer
    from tools.infer.utility import init_args

    options = init_args().parse_args([])
    options.use_gpu = True
    options.gpu_id = 0
    options.gpu_mem = 150
    options.rec_algorithm = "SVTR_LCNet"
    options.rec_image_shape = "3,48,320"
    options.rec_batch_num = 2
    options.rec_char_dict_path = str(UPSTREAM / "ppocr/utils/dict/ppocrv5_en_dict.txt")
    options.rec_model_dir = str(inference)
    options.use_space_char = True
    engine = TextRecognizer(options)

    def predict(paths):
        images = [cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) for path in paths]
        if any(image is None for image in images):
            raise ValueError("Could not decode a reader input.")
        predictions, _ = engine(images)
        return predictions

    return predict


def recognize(reader, rows, field):
    details = [{"source_key": row["source_key"], "display_type": row["display_type"],
                "expected": row["digits"], "prediction": None, "score": None, "image": row[field]}
               for row in rows]
    with_images = [row for row in details if row["image"] is not None]
    if with_images:
        results = reader([row["image"] for row in with_images])
        for row, (text, confidence) in zip(with_images, results, strict=True):
            row["prediction"] = text
            row["score"] = float(confidence)
    return details


def smoke():
    data = INPUTS / "reader-smoke"
    stock = export_inference(data, RUNS / "reader-stock", PRETRAINED)
    sample = load_json(INPUTS / "evaluation.json")["reader_smoke"]
    stock_report = RUNS / "reader-stock-smoke.json"
    if stock_report.is_file():
        stock_predictions = load_json(stock_report)["predictions"]
    else:
        stock_predictions = recognize(get_reader(stock), sample, "original")
        dump(stock_report, {"predictions": stock_predictions})
    inference = train("reader-smoke-run", data, 1, 2)
    reader = get_reader(inference)
    details = recognize(reader, sample, "original")
    assert any(row["expected"].startswith("0") for row in details)
    assert any(isinstance(row["prediction"], str) for row in details)
    dump(RUNS / "reader-smoke.json", {"passed": True, "gpu": gpu_probe(), "stock_predictions": stock_predictions, "predictions": details})


def fit():
    if not load_json(RUNS / "reader-smoke.json")["passed"]:
        raise RuntimeError("Reader smoke gate has not passed.")
    train("reader-trained", INPUTS / "reader", 30, 4)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "smoke", "train"))
    args = parser.parse_args()
    if args.phase == "probe":
        print(gpu_probe())
    elif args.phase == "smoke":
        RUNS.mkdir(parents=True, exist_ok=True)
        smoke()
    elif args.phase == "train":
        fit()
