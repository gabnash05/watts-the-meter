"""Fine-tune the v3 detector using the audited inputs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import SEED, WORK, read_json, sha_file, write_json


def train_detector(args):
    import torch
    from rfdetr import RFDETRNano

    torch.set_num_threads(2)
    signature = {split: sha_file(args.data / split / "_annotations.coco.json")
                 for split in ("train", "valid", "test")}
    weights = WORK / "rf-weights/rf-detr-nano.pth"
    config = {"data": signature, "pretrained_sha256": sha_file(weights), "batch": args.batch,
              "resolution": 384, "seed": SEED}
    run = args.output / "v3-run.json"
    resume = None
    if args.output.exists() and any(args.output.iterdir()):
        if not run.is_file() or read_json(run) != config:
            raise ValueError(f"Run inputs differ or are unverified: {args.output}")
        resume = args.output / "last.ckpt"
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if not state.get("optimizer_states") or not state.get("state_dict"):
            raise ValueError(f"Training state missing: {resume}")
        if state.get("epoch", -1) + 1 >= args.epochs:
            print(f"Run already reached {args.epochs} epoch(s).", flush=True)
            return
        del state
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(run, config)
    model = RFDETRNano(pretrain_weights=str(weights), resolution=384, freeze_encoder=True, group_detr=1)
    model.train(dataset_dir=str(args.data), output_dir=str(args.output), device="cuda",
                num_workers=0, batch_size=args.batch, grad_accum_steps=4, epochs=args.epochs,
                resume=str(resume) if resume else None, seed=SEED, run_test=False,
                tensorboard=False, wandb=False, multi_scale="off", lr=3e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=WORK / "data")
    parser.add_argument("--parseq-source", type=Path, default=WORK / "parseq-main")
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=4, metavar="1..8")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output = args.output.resolve()
    args.data = args.data.resolve()
    train_detector(args)
