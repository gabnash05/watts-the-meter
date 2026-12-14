"""Extract the Dryad recognition crops and preserve the publisher labels."""
import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import ARCHIVE, PREPARED, archive_rows, write_json


def prepare(archive_path, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Prepared output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=output.parent) as temporary:
        rows = list(archive_rows(archive))
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Duplicate Dryad image IDs.")
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        for row in rows:
            row["image"] = f'images/{row["id"]}'
            image = stage / row["image"]
            image.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(row["archive_path"]) as source, image.open("wb") as target:
                shutil.copyfileobj(source, target)
        write_json(stage / "manifest.json", rows)
        counts = dict(Counter(row["publisher_split"] for row in rows))
        write_json(stage / "summary.json", {"archive": archive_path.name, "counts": counts})
        stage.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=PREPARED)
    args = parser.parse_args()
    print(prepare(args.archive, args.output))
