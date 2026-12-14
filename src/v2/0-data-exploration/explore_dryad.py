"""Explore Dryad detection and recognition annotations directly from the archive."""
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import ARCHIVE, archive_rows, detection_inventory


def summarize(rows):
    counts = Counter()
    for row in rows:
        split = row["publisher_split"]
        counts[split, "total"] += 1
        counts[split, f'{row["wheel_count"]} wheels'] += 1
        if len(row["digits"]) != row["wheel_count"]:
            counts[split, "wrong transcription length"] += 1
        for flag in ("reversed", "half_word"):
            if row[flag]:
                counts[split, flag] += 1
    return {split: {key: n for (group, key), n in counts.items() if group == split}
            for split in ("train", "test")}


if __name__ == "__main__":
    from pprint import pprint

    with ZipFile(ARCHIVE) as archive:
        print("Detection subset")
        for split in ("train", "test"):
            summary, _ = detection_inventory(archive, split)
            pprint({split: summary})
        print("Recognition subset")
        pprint(summarize(archive_rows(archive)))
