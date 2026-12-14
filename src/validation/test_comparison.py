import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from collections import defaultdict

from PIL import Image
from audit import pixel_exposure, reachable
from common import DETECTORS, READERS, sha, verify_fingerprints
from compare import legacy_helpers, pipeline_predictions
from compare_report import write_report


class ComparisonTests(unittest.TestCase):
    def test_saved_review_fingerprint_after_move(self):
        with TemporaryDirectory() as folder, patch("common.ROOT", Path(folder)):
            review = Path(folder) / "src/v1/2-data-cleaning/.local-data/review-decisions.json"
            review.parent.mkdir(parents=True)
            review.write_text("[]", encoding="utf-8")
            audit = {"src-v1/2-data-cleaning/.local-data/review-decisions.json": sha(review)}
            verify_fingerprints(audit)
            review.write_text("[1]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed comparison input"):
                verify_fingerprints(audit)

    def test_pixel_overlap_and_linked_aliases(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("train", "same", "alias"):
                Image.new("RGB", (3, 2), "navy").save(folder / f"{name}.png")
            Image.new("RGB", (3, 2), "white").save(folder / "other.png")
            training = [{"path": folder / "train.png", "orientation": "stored"}]
            candidates = [(("photo", label), {"path": folder / f"{label}.png", "orientation": "stored"})
                          for label in ("same", "alias", "other")]
            graph = defaultdict(set, {("photo", "same"): {("crop", "linked")}})
            hits = pixel_exposure(training, candidates, graph)
            self.assertEqual(hits, {("photo", "same"), ("photo", "alias")})
            self.assertIn(("crop", "linked"), reachable(graph, hits))
            self.assertNotIn(("photo", "other"), reachable(graph, hits))

    def test_changed_fingerprint_requires_fresh_audit(self):
        with TemporaryDirectory() as temp:
            file = Path(temp) / "manifest"
            file.write_text("original")
            fingerprint = {str(file): sha(file)}
            verify_fingerprints(fingerprint)
            file.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed comparison input"):
                verify_fingerprints(fingerprint)

    def test_full_photo_denominator_and_exact_digits(self):
        *_, reading_record, _ = legacy_helpers()
        cases = [{"photo_id": f"p{i}", "reading_id": str(i)} for i in range(4)]
        readings = {str(i): {"id": str(i), "source": "sipl", "utility": "electricity",
                             "digits": "00123", "display_type": "rolling"} for i in range(4)}
        hits = {f"p{i}": {"box": [0, 0, 2, 2] if i else None, "iou": 0.0, "coverage": 0.0} for i in range(4)}
        keys = {("d", f"p{i}"): str(i) for i in range(1, 4)}
        guesses = {"1": ["123", 0.8], "2": ["12.3", 0.1], "3": ["00123", 0.9]}
        rows = pipeline_predictions("reader", "d", cases, readings, hits, keys, guesses, reading_record)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["exact"] for r in rows], [False, False, False, True])
        self.assertTrue(rows[0]["detector_miss"])
        self.assertIsNone(rows[2]["prediction"])
        self.assertIsNone(rows[0]["confidence"])

    def test_matrix_contains_each_pair_and_gallery(self):
        metrics = [{"stage": "pipeline", "group": "all", "detector": d.id, "model": r.id,
                    "exact": 3, "n": 4, "accuracy": 0.75} for d in DETECTORS for r in READERS]
        audit = {"photos": [1], "readings": [1], "pairs": [1, 2, 3, 4], "limitations": []}
        gallery = [{"model": READERS[0].id, "band": "Lowest", "confidence": 0.4, "source": "sipl",
                    "image": "example.jpg", "detail": "<guess>"}]
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_report(folder, audit, metrics, gallery)
            report = (folder / "index.html").read_text(encoding="utf-8")
            self.assertEqual(report.split("<h2>Detection</h2>")[0].count("3/4 (75.0%)"), 25)
            self.assertIn("src='example.jpg'", report)
            self.assertIn("&lt;guess&gt;", report)
            self.assertEqual(json.loads((folder / "confidence-examples.json").read_text(encoding="utf-8")), gallery)
