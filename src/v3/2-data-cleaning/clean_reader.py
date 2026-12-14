"""Check reader labels and exclude pixel duplicates, reserving held-out rows first."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import ELECTRIC, WATER, json_lines, pixels, read_json


def clean_reader_rows():
    electric_root = ELECTRIC / "reading-digits"
    water_root = WATER / "clean"
    electric = [r for r in json_lines(electric_root / "manifest.jsonl") if r["source"] in {"yuva-eb", "sipl"}]
    water = read_json(water_root / "manifest.json")

    def rows(root, items):
        result = [(root / item["image"], item["digits"]) for item in items]
        if any(not (label.isascii() and label.isdigit()) for _, label in result):
            raise ValueError(f"Invalid digit transcription in {root}")
        return result

    groups = {
        "electricity": rows(electric_root, [r for r in electric if r["split"] == "valid"]),
        "electricity_lcd": rows(electric_root, [r for r in electric if r["split"] == "valid" and r["source"] == "yuva-eb"]),
        "electricity_rolling": rows(electric_root, [r for r in electric if r["split"] == "valid" and r["source"] == "sipl"]),
        "water": rows(water_root, water["valid"]),
    }

    held_out = groups["electricity"] + groups["water"]
    held_out += rows(electric_root, [r for r in electric if r["split"] == "test"])
    held_out += rows(water_root, water["test"])
    seen = {pixels(path) for path, _ in held_out}
    exclusions = {"electricity": 0, "water": 0}

    def unique_training(items, source):
        unique = []
        for path, digits in items:
            key = pixels(path)
            if key in seen:
                exclusions[source] += 1
                continue
            seen.add(key)
            unique.append((path, digits))
        return unique

    train_e = unique_training(
        rows(electric_root, [r for r in electric if r["split"] == "train"]), "electricity"
    )
    train_w = unique_training(rows(water_root, water["train"]), "water")

    return train_e, train_w, groups, exclusions


if __name__ == "__main__":
    electricity, water, groups, excluded = clean_reader_rows()
    print("Unique training crops:", len(electricity), "electricity,", len(water), "water")
    print("Excluded duplicates:", excluded)
