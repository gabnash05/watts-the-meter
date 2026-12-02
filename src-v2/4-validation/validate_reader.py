"""Compare both readers on held-out Dryad crops and save per-crop predictions."""
import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

source = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(source), str(source / "3-training")]
from dryad import CLEAN, REPORTS, RUNS, read_json, write_json
from train_reader import EVAL_BATCH_LIMIT, get_reader


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def score_predictions(rows):
    groups = defaultdict(lambda: {"correct": 0, "total": 0, "character_errors": 0, "characters": 0})
    for row in rows:
        errors = edit_distance(row["prediction"], row["digits"])
        keys = ["all", f'{row["wheel_count"]}-wheel',
                "reversed" if row["reversed"] else "not-reversed",
                "half-word" if row["half_word"] else "not-half-word"]
        for key in keys:
            group = groups[key]
            group["correct"] += errors == 0
            group["total"] += 1
            group["character_errors"] += errors
            group["characters"] += len(row["digits"])
    for group in groups.values():
        group["exact_match"] = group["correct"] / group["total"]
        group["cer"] = group["character_errors"] / group["characters"]
    return dict(groups)


def evaluate(model, data, rows):
    reader = get_reader(model, batch=EVAL_BATCH_LIMIT)
    predictions = []
    for start in range(0, len(rows), 32):
        batch = rows[start:start + 32]
        raw = reader([(data / row["image"]).resolve() for row in batch])
        predictions.extend({**row, "prediction": text, "score": float(score)}
                           for row, (text, score) in zip(batch, raw, strict=True))
    return {"metrics": score_predictions(predictions), "predictions": predictions}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(split, data, runs, reports):
    output = reports / f"{split}.json"
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    manifest = data / "manifest.json"
    rows = read_json(manifest)[split]
    if not rows:
        raise ValueError(f"Empty split: {split}")
    models = {name: runs / name / "inference" for name in ("stock", "tuned")}
    signature = {
        "manifest": digest(manifest),
        "models": {name: {item: digest(path / item) for item in ("inference.json", "inference.pdiparams")}
                   for name, path in models.items()},
    }
    if split == "test":
        validation_path = reports / "valid.json"
        if not validation_path.is_file():
            raise ValueError("Run validation before opening the official test set.")
        validation = read_json(validation_path)
        if validation["signature"] != signature:
            raise ValueError("The input manifest or checkpoint files changed after validation.")
        selected = validation["selected"]
    results = {name: evaluate(path, data, rows) for name, path in models.items()}
    if split == "valid":
        stock = results["stock"]["metrics"]["all"]
        tuned = results["tuned"]["metrics"]["all"]
        stock_rank = (stock["correct"], -stock["character_errors"])
        tuned_rank = (tuned["correct"], -tuned["character_errors"])
        selected = "tuned" if tuned_rank > stock_rank else "stock"
    reports.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "split": split, "data": str(data), "runs": str(runs),
        "signature": signature, "selected": selected, "results": results,
    })
    return {name: result["metrics"]["all"] for name, result in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("valid", "test"))
    parser.add_argument("--data", type=Path, default=CLEAN)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, default=REPORTS)
    args = parser.parse_args()
    print(compare(args.split, args.data.resolve(), args.runs.resolve(), args.output.resolve()))
