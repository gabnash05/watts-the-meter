"""Find local meter checkpoints without moving training outputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local-data"
V2 = LOCAL / "dryad-v2"
SOURCES = {
    "v2": V2 / "runs",
    "v1": LOCAL / "training/runs",
    "v1-initial": LOCAL / "training/initial-reader-run",
}


def report(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def catalog():
    models = {"detector": {}, "reader": {}}
    for version, root in SOURCES.items():
        for path in sorted(root.glob("*/weights/*.pt")):
            key = f"{version}/{path.parent.parent.name}/{path.stem}"
            models["detector"][key] = path
        for weights in sorted(root.glob("*/inference/inference.pdiparams")):
            path = weights.parent
            if any((path / name).is_file() for name in ("inference.json", "inference.pdmodel")):
                models["reader"][f"{version}/{path.parent.name}"] = path
    work = LOCAL / "v3"
    reader = work / "reader-short/best.pt"
    if reader.is_file() and (work / "parseq-main/hubconf.py").is_file() and (work / "vendor").is_dir():
        models["reader"]["v3/parseq-tiny"] = reader
        selection = report(work / "reports/valid/selection.json")
        for utility, name in selection.get("selected", {}).items():
            checkpoint = Path(selection["checkpoints"][name]["path"])
            if checkpoint.is_file() and name in {"yolo-mixed", "yolo-water"}:
                models["detector"][f"v3/{utility}"] = checkpoint
    return models


def defaults(models):
    if "v3/electricity" in models["detector"] and "v3/parseq-tiny" in models["reader"]:
        return {"detector": "v3/electricity", "reader": "v3/parseq-tiny"}
    valid = V2 / "validation"
    detector = Path(report(valid / "detector-valid.json").get("checkpoint", ""))
    reader = report(valid / "valid.json").get("selected", "tuned")
    preferred = {"detector": f"v2/{detector.parent.parent.name}/{detector.stem}",
                 "reader": f"v2/{reader}"}
    return {stage: key if key in models[stage] else next(iter(models[stage]), None)
            for stage, key in preferred.items()}


def examples():
    data = V2 / "detection-clean"
    return {Path(row["image"]).stem: data / row["image"]
            for row in report(V2 / "test-showcase/predictions.json").get("examples", [])
            if (data / row["image"]).is_file()}
