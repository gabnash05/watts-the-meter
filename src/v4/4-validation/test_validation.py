import csv
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import evaluate
import report
import validate

sys.path.insert(0, str(validate.ROOT / "src/v4/3-training"))


def reader_counts():
    return {"by_group": {
        "electricity/tight": {"n": 2, "exact": 2, "edits": 0, "characters": 8},
        "water/tight": {"n": 8, "exact": 6, "edits": 2, "characters": 40},
        "electricity/wide": {"n": 1, "exact": 1, "edits": 0, "characters": 4},
        "water/wide": {"n": 3, "exact": 0, "edits": 3, "characters": 15},
    }}


class ValidationTests(unittest.TestCase):
    def test_reports_with_missing_legacy_loss(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            losses = [f"{phase}/{loss}" for phase in ("train", "val") for loss in validate.LOSSES]
            scores = [f"metrics/{metric}(B)" for metric in validate.DETECTOR_SCORES]
            with (folder / "results.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["epoch", *losses, *scores])
                writer.writerow([1, *[0.7 for _ in losses + scores]])
            data = reader_counts()
            (folder / "validation-01.json").write_text(json.dumps(data), encoding="utf-8")
            histories = (validate.detector_history(folder), *validate.reader_history(folder))
            self.assertIsNone(histories[1][0]["train_loss"])
            self.assertEqual(histories[1][0]["wide_exact_match"], 0.5)
            self.assertAlmostEqual(histories[1][0]["overall_exact_match"], 9 / 14)
            report.write_report(folder, histories, [], {})
            self.assertIn("Reader validation loss and training accuracy", (folder / "index.html").read_text(encoding="utf-8"))
            self.assertEqual(len(list(folder.glob("*.png"))), 5)

    def test_duplicate_reader_epochs_are_rejected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("validation-01.json", "validation-1.json"):
                (folder / name).write_text(json.dumps(reader_counts()), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique, consecutive"):
                validate.reader_history(folder)

    def test_pipeline_misses_remain_in_denominator_and_skip_reader_crop(self):
        row = {"id": "one", "source": "dryad", "utility": "water",
               "display_type": "rolling", "digits": "00125", "tight": "fixture.png"}
        photo = {"id": "photo"}
        pixels = Image.new("RGB", (10, 10))
        reader = type("Reader", (), {"read_many_with_confidence": lambda self, batch: [("125", 0.6), ("00125", 0.9)]})()
        stream = StringIO()
        with patch.dict(sys.modules, {"models": type("Models", (), {"open_rgb": lambda _: pixels.copy()})}):
            with patch.object(evaluate, "photo_pixels", return_value=pixels):
                metrics, _, records = evaluate.score_pipeline(reader, "fake", [(photo, row)],
                                                     {"photo": {"box": None, "iou": 0.0, "coverage": 0.0}}, stream)
        by_view = {item["view"]: item for item in metrics if item["group"] == "all"}
        self.assertEqual(by_view["full frame"]["accuracy"], 0.0)
        self.assertEqual(by_view["annotated crop"]["accuracy"], 1.0)
        self.assertEqual(by_view["detector crop"]["n"], 1)
        self.assertEqual(by_view["detector crop"]["cer"], 1.0)
        self.assertEqual(records[0]["photo_id"], "photo")
        self.assertIsNone(records[0]["confidence"])
        self.assertTrue(json.loads(stream.getvalue().splitlines()[-1])["detector_miss"])

    def test_invalid_reference_geometry_and_reader_strings(self):
        self.assertFalse(validate.inside((3, 0, 3, 4), (10, 10)))
        self.assertFalse(validate.inside((0, 0, 11, 4), (10, 10)))
        self.assertFalse(validate.digit_string("12.3"))
        self.assertFalse(validate.digit_string("١٢٣"))
        self.assertTrue(validate.digit_string("00125"))


if __name__ == "__main__":
    unittest.main()
