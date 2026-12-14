"""Fine-tune the v3 reader using the audited inputs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2-data-cleaning"))
from clean_reader import clean_reader_rows
from data import ELECTRIC, SEED, WATER, WORK, sha_file, write_json


def train_reader(args):
    import nltk
    import pytorch_lightning as pl
    import torch
    from torch.utils.data import DataLoader, Dataset

    from models import open_rgb, parseq_model, reader_transform

    pl.seed_everything(SEED)
    stock = WORK / "torch-hub/checkpoints/parseq_tiny-e7a21b54.pt"
    model = parseq_model(args.parseq_source, batch_size=args.batch, lr=0.0016)
    model.model.load_state_dict(torch.load(stock, map_location="cpu", weights_only=True), strict=True)
    transform = reader_transform(model.hparams.img_size)

    class Crops(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            path, label = self.rows[index]
            return transform(open_rgb(path)), label

    train_e, train_w, groups, exclusions = clean_reader_rows()

    def loader(dataset, shuffle=False):
        return DataLoader(Crops(dataset), batch_size=args.batch, shuffle=shuffle, num_workers=0)

    class Validation(pl.Callback):
        def __init__(self):
            self.best = (-1, 0)
            self.reports = {}

        @torch.inference_mode()
        def record(self, module, name):
            module.eval()
            results = {}
            for group, items in groups.items():
                exact = errors = characters = 0
                for images, labels in loader(items):
                    scores = module(images.to(module.device)).softmax(-1)
                    predictions, _ = module.tokenizer.decode(scores)
                    exact += sum(pred == label for pred, label in zip(predictions, labels))
                    errors += sum(nltk.edit_distance(pred, label) for pred, label in zip(predictions, labels))
                    characters += sum(map(len, labels))
                results[group] = {"exact": exact, "total": len(items),
                                  "character_errors": errors, "characters": characters}
            self.reports[name] = results
            write_json(args.output / "validation.json", self.reports)
            print(name, results, flush=True)
            electricity = results["electricity"]
            score = (electricity["exact"], -electricity["character_errors"])
            if name != "stock" and score > self.best:
                temporary = args.output / "best.tmp"
                torch.save(module.state_dict(), temporary)
                temporary.replace(args.output / "best.pt")
                self.best = score
            module.train()

        def on_train_epoch_end(self, trainer, module):
            self.record(module, f"epoch_{trainer.current_epoch + 1}")

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "v3-run.json", {
        "seed": SEED, "electricity_weight": 12, "electricity_unique": len(train_e),
        "water_unique": len(train_w), "duplicate_exclusions": exclusions,
        "batch": args.batch, "epochs": args.epochs,
        "stock_sha256": sha_file(stock), "electricity_manifest": sha_file(ELECTRIC / "reading-digits/manifest.jsonl"),
        "water_manifest": sha_file(WATER / "clean/manifest.json"),
    })
    callback = Validation()
    callback.record(model.cuda(), "stock")
    trainer = pl.Trainer(accelerator="gpu", devices=1, precision="16-mixed", max_epochs=args.epochs,
                         accumulate_grad_batches=2, logger=False, enable_checkpointing=False,
                         enable_model_summary=False, callbacks=[callback])
    trainer.fit(model, train_dataloaders=loader(train_w + train_e * 12, shuffle=True))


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
    train_reader(args)
