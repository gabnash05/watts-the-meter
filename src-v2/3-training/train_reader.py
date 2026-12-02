"""Fine-tune and export one PP-OCRv5 mobile reader for Dryad crops."""
import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import CLEAN, LOCAL, RUNS, SEED, write_json

TRAINING = LOCAL / "training"
ASSETS = TRAINING / "assets"
UPSTREAM = ASSETS / "PaddleOCR-3.3.2"
OFFICIAL_CONFIG = UPSTREAM / "configs/rec/PP-OCRv5/multi_language/en_PP-OCRv5_mobile_rec.yaml"
PRETRAINED = ASSETS / "en_PP-OCRv5_mobile_rec_pretrained.pdparams"
EVAL_BATCH_LIMIT = 8
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PADDLE_HOME", str(TRAINING / "paddle-cache"))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(TRAINING / "paddlex-cache"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def gpu_probe():
    import paddle

    if not paddle.device.is_compiled_with_cuda() or not paddle.device.cuda.device_count():
        raise RuntimeError("The reader requires a working PaddlePaddle CUDA installation.")
    paddle.set_device("gpu:0")
    probe = paddle.arange(8).square().sum().item()
    assert probe == 140
    return {
        "paddle": paddle.__version__, "cuda": paddle.version.cuda(),
        "device": paddle.device.cuda.get_device_name(0), "probe": probe,
    }


def training_config(data, run, epochs, batch, pretrained, *, smoke=False, pad_validation=True):
    import yaml

    train_list = data / ("smoke-train.txt" if smoke else "train.txt")
    config = yaml.safe_load(OFFICIAL_CONFIG.read_text(encoding="utf-8"))
    batches = (len(train_list.read_text(encoding="utf-8").splitlines()) + batch - 1) // batch
    # PaddleOCR v3.3.2 skips the final loader batch on Windows.
    evaluation_interval = max(1, batches - int(sys.platform == "win32"))
    config["Global"].update(
        use_gpu=True, distributed=False, seed=SEED, epoch_num=epochs, print_batch_step=5 if epochs == 1 else 20,
        pretrained_model=str(pretrained), save_model_dir=str(run), save_epoch_step=10,
        eval_batch_step=[0, evaluation_interval], save_inference_dir=str(run / "inference"),
    )
    config["Optimizer"]["lr"].update(learning_rate=.0002, warmup_epoch=0 if epochs == 1 else 2)
    config["Train"]["dataset"].update(data_dir=str(data), label_file_list=[str(train_list)])
    # Whole register strings remain intact during training.
    config["Train"]["dataset"]["transforms"] = [
        transform for transform in config["Train"]["dataset"]["transforms"] if "RecConAug" not in transform
    ]
    config["Train"]["sampler"].update(first_bs=batch, fix_bs=True, scales=[[320, 48]])
    config["Train"]["loader"].update(batch_size_per_card=batch, num_workers=0, drop_last=False)
    validation = data / ("smoke-val.txt" if smoke else "val.txt")
    eval_batch = EVAL_BATCH_LIMIT
    if sys.platform == "win32" and pad_validation:
        # The pinned Windows PaddleOCR trainer never scores its final loader batch.
        # Align the real rows to a complete batch and append a disposable batch.
        rows = validation.read_text(encoding="utf-8").splitlines()
        if not rows:
            raise ValueError("Reader validation needs at least one labeled crop.")
        # The evaluation batch is independent of the training batch.
        eval_batch = next(size for size in range(EVAL_BATCH_LIMIT, 0, -1) if len(rows) % size == 0)
        validation = run / "windows-val-with-disposable-batch.txt"
        validation.write_text("\n".join(rows + rows[:eval_batch]) + "\n",
                              encoding="utf-8", newline="\n")
    config["Eval"]["dataset"].update(data_dir=str(data), label_file_list=[str(validation)])
    config["Eval"]["loader"].update(batch_size_per_card=eval_batch, num_workers=0, shuffle=False)
    return config


def save_config(path, data):
    import yaml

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


def export_inference(run, weights):
    run.mkdir(parents=True, exist_ok=True)
    inference = run / "inference"
    if all((inference / name).is_file() for name in ("inference.json", "inference.pdiparams")):
        return inference
    import yaml

    config = run / "export.yml"
    export = yaml.safe_load(OFFICIAL_CONFIG.read_text(encoding="utf-8"))
    export["Global"].update(pretrained_model=str(weights), save_inference_dir=str(inference),
                            infer_mode=True, distributed=False)
    save_config(config, export)
    run_upstream("export_model.py", config, run / "export.log")
    if not all((inference / name).is_file() for name in ("inference.json", "inference.pdiparams")):
        raise RuntimeError(f"Export produced no Paddle inference checkpoint in {inference}")
    return inference


def train(run, data, epochs, batch, *, smoke=False):
    log = run / "train.log"
    latest = run / "latest.pdparams"
    run.mkdir(parents=True)
    config = run / "config.yml"
    save_config(config, training_config(data, run, epochs, batch, PRETRAINED, smoke=smoke))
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
    if not checkpoint.is_file() and smoke:
        # Score the last smoke checkpoint directly on the small validation set.
        checkpoint = latest
    if not checkpoint.is_file():
        raise RuntimeError(f"No validation-selected checkpoint: {checkpoint}")
    inference = export_inference(run, checkpoint)
    write_json(run / "run-summary.json", {**gpu_probe(), "checkpoint": str(checkpoint), "inference": str(inference),
                                   "epochs": epochs, "batch": batch, "loss_logs": len(losses),
                                   "validation_cases": len((data / ("smoke-val.txt" if smoke else "val.txt")).read_text(encoding="utf-8").splitlines())})
    return inference


def get_reader(inference, batch=2):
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
    options.rec_batch_num = batch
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



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "smoke", "train"))
    parser.add_argument("--data", type=Path, default=CLEAN)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error("--batch and --epochs must be positive")
    print(gpu_probe())
    if args.phase != "probe":
        runs, data = args.runs.resolve(), args.data.resolve()
        if not OFFICIAL_CONFIG.is_file() or not PRETRAINED.is_file():
            parser.error("Missing PaddleOCR source or pretrained weights. See the training README.")
        if not (data / "manifest.json").is_file():
            parser.error("Prepare and clean the Dryad crops first.")
        if args.phase == "smoke":
            run = runs / "smoke"
            inference = train(run, data, 1, args.batch, smoke=True)
            image = (data / (data / "smoke-val.txt").read_text(encoding="utf-8")
                     .splitlines()[0].split("\t")[0]).resolve()
            print(get_reader(inference)([image]))
            write_json(run / "passed.json", {"batch": args.batch})
        else:
            from dryad import read_json

            gate = runs / "smoke/passed.json"
            if not gate.is_file() or read_json(gate)["batch"] != args.batch:
                parser.error("Run smoke successfully at the same batch size first.")
            export_inference(runs / "stock", PRETRAINED)
            print(train(runs / "tuned", data, args.epochs, args.batch))
