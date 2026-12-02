"""Regression checks for the dataset cleaner's exclusions, decisions, and outputs."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from clean_datasets import (
    Sample, apply_decisions, export_datasets, inspect_image, read_json,
    remove_exact_duplicates, review_case, write_json,
)


class CleanerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def sample(self, identifier, split="train", digits="00123", dataset="reading-digits"):
        row = {
            "source_key": f"sipl/{split}/{identifier}", "source": "sipl",
            "split": split, "image": f"{split}/{identifier}.png", "digits": digits,
            "width": 60, "height": 40, "window_count": 1, "wheel_in_transition": True,
        }
        return Sample(dataset, row)

    def make_image(self, sample):
        path = self.root / sample.dataset / sample.image
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (60, 40), "gray").save(path)
        return path

    def test_missing_and_corrupt_images_have_explicit_exclusions(self):
        sample = self.sample("broken")
        inspect_image(sample, self.root / sample.dataset, "00123")
        self.assertEqual(sample.reason, "missing_image")
        self.make_image(sample).write_bytes(b"broken image")
        inspect_image(sample, self.root / sample.dataset, "00123")
        self.assertEqual(sample.reason, "unreadable_image")

    def test_out_of_bounds_box_and_mismatched_transcription_are_excluded(self):
        detector = self.sample("wrong-box", dataset="localization")
        self.make_image(detector)
        label = ({"width": 60, "height": 40}, [{"category_id": 1, "bbox": [50, 5, 20, 20]}], 1)
        inspect_image(detector, self.root / detector.dataset, label)
        self.assertEqual(detector.reason, "invalid_reading_windows")
        reader = self.sample("wrong-label")
        self.make_image(reader)
        inspect_image(reader, self.root / reader.dataset, "123")
        self.assertEqual(reader.reason, "invalid_or_mismatched_reading")

    def test_exact_copies_keep_the_holdout_and_conflicting_copies_are_quarantined(self):
        for digits, expected_case_count in (("00123", 0), ("00124", 1)):
            with self.subTest(digits=digits):
                train = self.sample("copy")
                test = self.sample("original", "test", digits)
                for sample in (train, test):
                    self.make_image(sample)
                    inspect_image(sample, self.root / sample.dataset, sample.row["digits"])
                cases = remove_exact_duplicates([train, test])
                self.assertEqual(len(cases), expected_case_count)
                if cases:
                    self.assertEqual(train.reason, "conflicting_readings")
                    self.assertEqual(test.reason, "conflicting_readings")
                    self.assertEqual({member["digits"] for member in cases[0]["members"]}, {"00123", "00124"})
                else:
                    self.assertEqual(train.reason, "exact_duplicate")
                    self.assertEqual(train.related, test.key)
                    self.assertIsNone(test.reason)

    def test_uncertain_overlap_keeps_both_and_confirmed_overlap_preserves_test(self):
        train = self.sample("train-photo")
        test = self.sample("test-photo", "test")
        case = review_case("overlap", ["suspected_split_overlap"], [train.preview(), test.preview()],
                           source_keys=[train.key, test.key])
        path = self.root / "decisions.json"
        for action, reason in (("uncertain", None), ("same_meter", "confirmed_split_overlap")):
            write_json(path, {"audit_id": "current", "decisions": [{"case_id": case["case_id"], "action": action}]})
            apply_decisions([train, test], [case], "current", path)
            self.assertEqual(train.reason, reason)
            self.assertIsNone(test.reason)
        with self.assertRaisesRegex(ValueError, "different audit"):
            apply_decisions([train, test], [case], "other", path)

    def test_conflicting_label_can_be_resolved_by_a_confirmed_digit_string(self):
        originals = [self.sample("train-copy"), self.sample("held-out-copy", "test", "00124")]
        for sample in originals:
            self.make_image(sample)
            inspect_image(sample, self.root / sample.dataset, sample.row["digits"])
        cases = remove_exact_duplicates(originals)
        decisions = self.root / "decisions.json"
        write_json(decisions, {"audit_id": "current", "decisions": [{
            "case_id": cases[0]["case_id"], "action": "correct_reading", "reading": "000124",
        }]})
        apply_decisions(originals, cases, "current", decisions)
        train, test = originals
        self.assertEqual(train.reason, "exact_duplicate")
        self.assertIsNone(test.reason)
        self.assertEqual(test.row["digits"], "000124")

    def test_export_rebuilds_valid_artifacts_and_keeps_flagged_transitions(self):
        detector = self.sample("window", dataset="localization")
        reader = self.sample("wheel", "test")
        for sample in (detector, reader):
            self.make_image(sample)
            write_json(self.root / sample.dataset / "summary.json", {"dataset": sample.dataset})
        labels = ({"width": 60, "height": 40}, [{"category_id": 1, "bbox": [1, 2, 45, 30]}], 1)
        inspect_image(detector, self.root / detector.dataset, labels)
        inspect_image(reader, self.root / reader.dataset, "00123")
        self.assertIn("wheel_transition", reader.flags)
        self.assertIsNone(reader.reason)
        output = self.root / "export"
        self.assertEqual(export_datasets(output, self.root, [detector, reader], "audit", 1, 0), 2)
        coco = read_json(output / "localization/train/_annotations.coco.json")
        self.assertEqual(coco["annotations"][0]["bbox"], [1, 2, 45, 30])
        self.assertEqual(coco["annotations"][0]["image_id"], coco["images"][0]["id"])
        labels = (output / "reading-digits/rec_gt_test.txt").read_text(encoding="utf-8")
        self.assertEqual(labels, "test/wheel.png\t00123\n")
        self.assertEqual((output / "reading-digits" / reader.image).read_bytes(),
                         (self.root / reader.dataset / reader.image).read_bytes())


if __name__ == "__main__":
    unittest.main()
