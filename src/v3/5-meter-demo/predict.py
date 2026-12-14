"""Read one local meter photo using the validation-selected configuration."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from data import WORK, read_json, sha_file, write_json
from models import Detector, Reader, open_rgb, predict


READER = WORK / "reader-short/best.pt"


def main(args):
    torch.set_num_threads(2)
    config = read_json(args.selection)
    kind = config["selected"][args.utility]
    saved = config["checkpoints"][kind]
    checkpoint = Path(saved["path"])
    if sha_file(checkpoint) != saved["sha256"] or sha_file(args.reader) != config["reader_sha256"]:
        raise ValueError("Checkpoint differs from the validation selection.")
    detector = Detector(kind, checkpoint, args.device, config["threshold"])
    reader = Reader(args.reader, args.device)
    result, crop = predict(open_rgb(args.photo), detector, reader)
    result["status"] = "confirm" if result["digits"] is not None else "retake_or_enter"
    args.output.mkdir(parents=True, exist_ok=False)
    if crop is not None:
        crop.save(args.output / "register.png")
    write_json(args.output / "prediction.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--utility", choices=("electricity", "water"), required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--reader", type=Path, default=READER)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
