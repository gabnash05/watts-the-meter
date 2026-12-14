"""Compare stock and tuned readers and score paired electricity images."""

import argparse
from collections import defaultdict
from pathlib import Path

from validation_paths import DEFAULT_OUTPUT, INPUTS, RUNS, dump, load_json


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def score_predictions(details):
    counts = defaultdict(lambda: [0, 0, 0, 0])
    for row in details:
        for key in ("all", row["display_type"]):
            count = counts[key]
            count[0] += row["prediction"] == row["expected"]
            count[1] += 1
            count[2] += edit_distance(row["prediction"] or "", row["expected"])
            count[3] += len(row["expected"])
    return {key: {"correct": c[0], "total": c[1], "exact_match": c[0] / c[1],
                  "character_errors": c[2], "characters": c[3], "cer": c[2] / c[3]}
            for key, c in sorted(counts.items())}


def score(reader, rows, field, output):
    from train_reader import recognize

    details = recognize(reader, rows, field)
    report = score_predictions(details)
    dump(output, {"metrics": report, "predictions": details})
    return report


def compare(output):
    from train_reader import get_reader

    output.mkdir(parents=True, exist_ok=True)
    if (output / "reader-selection.json").exists():
        raise FileExistsError(f"Reader comparison already exists in {output}. Choose a fresh --output.")
    tuned = Path(load_json(RUNS / "reader-trained" / "run-summary.json")["inference"])
    rows = [row for row in load_json(INPUTS / "evaluation.json")["reader"] if row["split"] == "valid"]
    stock = RUNS / "reader-stock" / "inference"
    stock_report = output / "reader-stock-valid.json"
    if stock_report.is_file():
        baseline = load_json(stock_report)["metrics"]
    else:
        baseline = score(get_reader(stock), rows, "original", stock_report)
    trained = score(get_reader(tuned), rows, "original", output / "reader-tuned-valid.json")
    # Retain the simpler baseline if the tuned model has no measured advantage.
    baseline_rank = (baseline["all"]["correct"], -baseline["all"]["character_errors"])
    tuned_rank = (trained["all"]["correct"], -trained["all"]["character_errors"])
    best = tuned if tuned_rank > baseline_rank else stock
    dump(output / "reader-selection.json", {"selected": str(best), "stock": baseline, "tuned": trained})


def paired(review, split):
    from train_reader import get_reader

    if (review / f"end-to-end-{split}.json").exists():
        raise FileExistsError(f"Paired OCR results already exist for {split} in {review}.")
    if split == "test" and not (review / "end-to-end-valid.json").is_file():
        raise RuntimeError("Run validation before evaluating the held-out test set.")
    rows = load_json(review / f"reader-{split}-inputs.json")
    reader = get_reader(Path(load_json(review / "reader-selection.json")["selected"]))
    reports = {}
    for name, field in (("full_frame", "full_frame"), ("manual_crop", "original"),
                        ("detector_crop", "detector_crop")):
        reports[name] = score(reader, rows, field, review / f"ocr-{split}-{name}.json")
    dump(review / f"end-to-end-{split}.json", reports)
    print(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("compare", "pair-valid", "pair-test"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "compare":
        compare(output)
    else:
        paired(output, args.phase.removeprefix("pair-"))
