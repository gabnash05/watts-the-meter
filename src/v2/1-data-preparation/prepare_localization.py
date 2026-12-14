"""Extract Dryad detection images and convert register masks to tight boxes."""
import argparse
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import ARCHIVE, DETECTION_PREPARED, detection_inventory, write_json


def prepare(archive_path, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Detection preparation already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        inventory, rows = {}, []
        for split in ("train", "test"):
            summary, pairs = detection_inventory(archive, split)
            inventory[split] = summary
            folder = stage / "images" / split
            folder.mkdir(parents=True)
            for pair in pairs:
                row = {"id": f'{split}/{pair["filename"]}', "publisher_split": split,
                       "photo_member": pair["image"], "mask_member": pair["mask"],
                       "flags": pair["flags"], "image": f'images/{split}/{pair["filename"]}'}
                rows.append(row)
                photo_bytes = archive.read(pair["image"])
                try:
                    with Image.open(BytesIO(photo_bytes)) as photo:
                        photo.verify()
                        width, height = photo.size
                    with Image.open(BytesIO(archive.read(pair["mask"]))) as image:
                        mask = image.convert("L")
                except (OSError, UnidentifiedImageError):
                    row["issue"] = "unreadable_image_or_mask"
                    continue
                if mask.size != (width, height):
                    row["issue"] = "mask_size_mismatch"
                    continue
                box = mask.getbbox()
                if box is None:
                    row["issue"] = "empty_mask"
                    continue
                row.update(width=width, height=height, box=box)
                (stage / row["image"]).write_bytes(photo_bytes)
        write_json(stage / "manifest.json", rows)
        write_json(stage / "summary.json", {"archive": archive_path.name, "inventory": inventory})
        stage.rename(output)
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=DETECTION_PREPARED)
    args = parser.parse_args()
    print(prepare(args.archive, args.output))
