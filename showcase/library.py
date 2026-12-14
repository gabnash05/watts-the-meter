"""Find local meter checkpoints without moving training outputs."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local-data"
V2 = LOCAL / "dryad-v2"
PARSEQ_READERS = {"v4/parseq-tiny", "v4/parseq-tiny-wide"}
SHARED_DETECTOR = "v4/yolo11n-shared"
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
    full_training = LOCAL / "v4/full-training"
    readers = {
        "v4/parseq-tiny": full_training / "reader-20epoch/best-overall.pt",
        "v4/parseq-tiny-wide": full_training / "reader-20epoch/best-wide.pt",
    }
    if (work / "parseq-main/hubconf.py").is_file():
        models["reader"].update({key: path for key, path in readers.items() if path.is_file()})
    detector = full_training / "detector/weights/best.pt"
    if detector.is_file():
        models["detector"][SHARED_DETECTOR] = detector

    selection = report(work / "reports/valid/selection.json")
    for utility, name in selection.get("selected", {}).items():
        checkpoint = Path(selection["checkpoints"][name]["path"])
        if checkpoint.is_file() and name in {"yolo-mixed", "yolo-water"}:
            models["detector"][f"v3/{utility}"] = checkpoint
    return models


def defaults(models):
    if "v3/electricity" in models["detector"] and "v4/parseq-tiny" in models["reader"]:
        return {"detector": "v3/electricity", "reader": "v4/parseq-tiny"}
    valid = V2 / "validation"
    detector = Path(report(valid / "detector-valid.json").get("checkpoint", ""))
    reader = report(valid / "valid.json").get("selected", "tuned")
    preferred = {"detector": f"v2/{detector.parent.parent.name}/{detector.stem}",
                 "reader": "v4/parseq-tiny" if "v4/parseq-tiny" in models["reader"] else f"v2/{reader}"}
    return {stage: key if key in models[stage] else next(iter(models[stage]), None)
            for stage, key in preferred.items()}


@dataclass(frozen=True)
class TestPhoto:
    path: Path
    utility: str
    display_type: str | None


def examples():
    folder = ROOT / "showcase/samples-2"
    manifest = LOCAL / "prepared-clean/localization/manifest.jsonl"
    sipl_types = {}
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["source"] == "sipl" and row.get("display_type") in {"lcd", "rolling"}:
                    sipl_types[Path(row["image"]).stem] = row["display_type"]
    result = {}
    for path in sorted(folder.glob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        stem = path.stem.lower()
        if stem.startswith("sipl_"):
            utility, display_type = "electricity", sipl_types.get(stem)
        elif stem.startswith("yuva-eb_"):
            utility, display_type = "electricity", "lcd"
        elif re.fullmatch(r"(?:train|test)\d+", stem):
            utility, display_type = "water", "rolling"
        else:
            continue
        result[path.stem] = TestPhoto(path, utility, display_type)
    return result
