"""Fine-tune stock PARSeq-Tiny on every labeled v4 reader training record."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from recipe_data import INVENTORY, LOCAL, SEED, V3, WORK, inventory
from recipe_trials import digest, prepare_runtime, reader_metrics, write

STOCK_READER = V3 / "torch-hub/checkpoints/parseq_tiny-e7a21b54.pt"


def view_for(row, epoch, wide_first):
    if "wide" in row and (epoch % 2 == 0) == (row["id"] in wide_first):
        return "wide"
    return "tight"


def first_wide(rows):
    """Start half the paired cases in each source/digit group with a wide view."""
    from collections import defaultdict

    groups = defaultdict(list)
    for row in rows:
        if "wide" in row:
            groups[row["source"], len(row["digits"])].append(row["id"])
    return {key for ids in groups.values() for key in sorted(ids)[::2]}


def save_local_checkpoint(torch, checkpoint, path):
    """Write the trainer state on the output volume before replacing the checkpoint."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validation_summary(metrics):
    groups = metrics["by_group"]

    def pooled(view):
        rows = [groups[f"{utility}/{view}"] for utility in ("electricity", "water")]
        return {key: sum(row[key] for row in rows) for key in ("n", "exact", "edits", "characters")}

    tight, wide = pooled("tight"), pooled("wide")
    return {
        "overall_exact_match": (tight["exact"] + wide["exact"]) / (tight["n"] + wide["n"]),
        "overall_character_error_rate": (tight["edits"] + wide["edits"]) / (tight["characters"] + wide["characters"]),
        "tight_exact_match": tight["exact"] / tight["n"],
        "wide_exact_match": metrics["score"],
        "wide_character_error_rate": -metrics["secondary"],
    }


def update_bests(best, summary, epoch):
    improved = []
    for name in ("overall", "wide"):
        score = summary[f"{name}_exact_match"]
        if name not in best or score > best[name]["score"]:
            best[name] = {"epoch": epoch, "score": score}
            improved.append(name)
    return improved


def train(args, train_rows, valid_rows):
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
    torch = prepare_runtime()
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.plugins.io import TorchCheckpointIO
    from torch.utils.data import DataLoader, Dataset, Sampler
    from models import open_rgb, parseq_model, reader_transform

    output = args.output.resolve()
    run_record = output / "inputs.json"
    last = output / "last.ckpt"
    settings = {"manifest_sha256": digest(INVENTORY / "reader.jsonl"),
                "weights_sha256": digest(STOCK_READER), "seed": SEED,
                "epochs": args.epochs, "patience": args.patience, "batch": args.batch, "accumulate": args.accumulate,
                "peak_lr": args.lr, "train_readings": len(train_rows), "validation_readings": len(valid_rows)}
    if args.resume:
        if not run_record.is_file() or not last.is_file():
            raise FileNotFoundError("Resume requires inputs.json and last.ckpt in the run directory.")
        if json.loads(run_record.read_text(encoding="utf-8")) != settings:
            raise ValueError("Resume requires the same data, starting weights and settings.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(run_record, settings)
    pl.seed_everything(SEED, workers=True)

    # The pinned PARSeq optimizer scales the configured rate by effective batch / 256 on one GPU.
    configured_lr = args.lr * 256 / (args.batch * args.accumulate)
    model = parseq_model(V3 / "parseq-main", batch_size=args.batch, lr=configured_lr, warmup_pct=0.075)
    model.model.load_state_dict(torch.load(STOCK_READER, map_location="cpu", weights_only=True), strict=True)
    transform = reader_transform(model.hparams.img_size)
    wide_first = first_wide(train_rows)

    class Crops(Dataset):
        epoch = 0

        def __len__(self):
            return len(train_rows)

        def __getitem__(self, index):
            row = train_rows[index]
            view = view_for(row, self.epoch, wide_first)
            return transform(open_rgb(LOCAL / row[view])), row["digits"]

    crops = Crops()

    class EpochSampler(Sampler):
        def set_epoch(self, epoch):
            crops.epoch = epoch

        def __iter__(self):
            order = torch.randperm(len(crops), generator=torch.Generator().manual_seed(SEED + crops.epoch))
            return iter(order.tolist())

        def __len__(self):
            return len(crops)

    class Validation(pl.Callback):
        def __init__(self):
            self.best = {}

        def state_dict(self):
            return {"best": self.best}

        def load_state_dict(self, state_dict):
            self.best = state_dict["best"]

        def on_train_epoch_start(self, trainer, system):
            self.loss_sum = torch.zeros((), device=system.device)
            self.readings = 0
            self.start_lr = trainer.optimizers[0].param_groups[0]["lr"]

        def on_train_batch_end(self, trainer, system, outputs, batch, batch_idx):
            batch_size = len(batch[1])
            # Lightning divides the callback loss by the gradient accumulation factor.
            self.loss_sum += outputs["loss"].detach().float() * (batch_size * args.accumulate)
            self.readings += batch_size

        @torch.inference_mode()
        def evaluate(self, system):
            was_training = system.training
            system.eval()

            def read_many(images):
                batch = torch.stack([transform(image) for image in images]).to(system.device)
                probabilities = system.model(system.tokenizer, batch).softmax(-1)
                return system.tokenizer.decode(probabilities)[0]

            try:
                return reader_metrics(SimpleNamespace(read_many=read_many), valid_rows)
            finally:
                system.train(was_training)

        def on_fit_start(self, trainer, system):
            if not args.resume:
                metrics = self.evaluate(system)
                write(output / "stock-validation.json", dict(metrics, **validation_summary(metrics)))

        def on_train_epoch_end(self, trainer, system):
            epoch = trainer.current_epoch + 1
            metrics = self.evaluate(system)
            summary = validation_summary(metrics)
            improved = update_bests(self.best, summary, epoch)
            for name in improved:
                save_local_checkpoint(torch, system.state_dict(), output / f"best-{name}.pt")
            stale_epochs = epoch - max(result["epoch"] for result in self.best.values())
            loss = self.loss_sum.item() / self.readings
            write(output / f"validation-{epoch:02d}.json", dict(
                metrics, **summary, epoch=epoch, train_loss=loss,
                lr_start=self.start_lr, lr_end=trainer.optimizers[0].param_groups[0]["lr"],
                best=self.best, epochs_without_improvement=stale_epochs,
            ))
            print(f"Epoch {epoch}: loss {loss:.4f}, overall exact {summary['overall_exact_match']:.2%}, "
                  f"wide exact {summary['wide_exact_match']:.2%}", flush=True)
            if stale_epochs >= args.patience:
                print(f"Early stopping after {stale_epochs} epochs without improvement on either score.", flush=True)
                trainer.should_stop = True

    class LocalCheckpointIO(TorchCheckpointIO):
        def save_checkpoint(self, checkpoint, path, storage_options=None):
            if storage_options is not None:
                raise TypeError("The local checkpoint writer does not accept storage options.")
            save_local_checkpoint(torch, checkpoint, path)

    checkpoint = ModelCheckpoint(dirpath=output, filename="last", save_top_k=1,
                                 every_n_epochs=1, save_on_train_epoch_end=True,
                                 enable_version_counter=False)
    trainer = pl.Trainer(
        accelerator="gpu", devices=1, precision="16-mixed", max_epochs=args.epochs,
        accumulate_grad_batches=args.accumulate, gradient_clip_val=20, deterministic=True,
        logger=False, num_sanity_val_steps=0, callbacks=[Validation(), checkpoint],
        plugins=[LocalCheckpointIO()],
    )
    loader = DataLoader(crops, batch_size=args.batch, sampler=EpochSampler(), num_workers=0)
    trainer.fit(model, train_dataloaders=loader, ckpt_path=str(last) if args.resume else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "full-training/reader-20epoch")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4, help="Epochs without improvement on either exact-match score")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5, help="Effective peak AdamW learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume using the run directory's last.ckpt")
    parser.add_argument("--check-data", action="store_true", help="Print inventory and view counts without fitting")
    args = parser.parse_args()
    if args.lr <= 0 or min(args.epochs, args.patience, args.batch, args.accumulate) < 1:
        parser.error("Use positive epochs, patience, batch, accumulation and learning rate.")
    training, validation = (inventory("reader", split) for split in ("train", "valid"))
    wide_first = first_wide(training)
    print("Training readings:", len(training), dict(Counter(row["source"] for row in training)), flush=True)
    print("Wide views per alternating epoch:", len(wide_first),
          sum("wide" in row for row in training) - len(wide_first), flush=True)
    print("Validation readings:", len(validation), "| views:", len(validation) + sum("wide" in row for row in validation), flush=True)
    if not args.check_data:
        train(args, training, validation)


if __name__ == "__main__":
    main()
