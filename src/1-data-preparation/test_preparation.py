"""Fast checks for split integrity and source label conversion."""

import unittest
from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from preparation import Photo, assign_splits, padded_digit_box, split_audit
from prepare_localization import DRYAD_TRAIN, dryad_samples, localization_samples
from prepare_reading import electricity_readings


def photo(source, split, identifier, fingerprint, labels=(), signature=0):
    return Photo(source, split, str(identifier), f"{identifier}.jpg", 100, 50,
                 tuple(labels), fingerprint, signature, 1)


class SplitTests(unittest.TestCase):
    def test_keep_held_out_duplicate_and_same_meter_group(self):
        original = photo("emr", "train", 1, "same")
        duplicate = photo("sipl", "test", 1, "same")
        other_capture = photo("sipl", "valid", 2, "other")
        unsplit = photo("yuva-eb", None, 3, "new")
        photos = [original, duplicate, other_capture, unsplit]
        groups = {duplicate.key: "meter-a", other_capture.key: "meter-a", unsplit.key: "meter-a"}

        result = assign_splits(photos, groups)

        self.assertEqual({assignment.split for assignment in result.values()}, {"test"})
        self.assertFalse(result[original.key].eligible)
        self.assertFalse(result[other_capture.key].eligible)
        self.assertTrue(result[duplicate.key].eligible)
        self.assertTrue(result[unsplit.key].eligible)

    def test_yuva_uses_deterministic_grouped_split(self):
        photos = [photo("yuva-eb", None, i, f"bytes-{i}") for i in range(11)]
        groups = {photos[0].key: "same-meter", photos[1].key: "same-meter"}

        result = assign_splits(photos, groups)

        self.assertEqual(result, assign_splits(list(reversed(photos)), groups))
        self.assertEqual(result[photos[0].key].split, result[photos[1].key].split)
        self.assertEqual({assignment.split for assignment in result.values()}, {"train", "valid", "test"})

    def test_similar_cross_split_photos_are_flagged_without_merging(self):
        photos = [photo("emr", "train", 1, "one", signature=0),
                  photo("sipl", "test", 2, "two", signature=3)]
        assignments = assign_splits(photos, {})

        _, flagged = split_audit(photos, assignments)

        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["hash_distance"], 2)
        self.assertTrue(all(assignment.eligible for assignment in assignments.values()))


class ConversionTests(unittest.TestCase):
    def test_yuva_padding_clips_to_the_photo_without_shrinking_digits(self):
        sample = photo("yuva-eb", None, 1, "bytes", (("Text 0", (0, 39, 10, 11)),
                                                   ("Text 3", (9, 39, 11, 11))))
        self.assertEqual(padded_digit_box(sample), (0, 37, 22, 13))

    def test_emr_preserves_multiple_windows_and_rejects_invalid_coordinates(self):
        windows = [(2, 4, 20, 10), (40, 5, 25, 10), (-1, 0, 5, 8)]
        sample = photo("emr", "train", 4, "bytes", [("reading", box) for box in windows])
        exclusions = []

        result = localization_samples([sample], assign_splits([sample], {}), exclusions)

        self.assertEqual(result[0].boxes, tuple(windows[:2]))
        self.assertEqual(exclusions[0]["reason"], "invalid_window_boxes")

    def test_dryad_window_uses_mask_pixels_and_stays_in_training(self):
        def png(image):
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()

        contents = BytesIO()
        mask = Image.new("L", (30, 20))
        mask.paste(255, (3, 5, 21, 12))
        with ZipFile(contents, "w") as archive:
            archive.writestr(f"{DRYAD_TRAIN}/train_class_label_CSV.csv", "sample.png,0,0,0,0,0,1,0")
            archive.writestr(f"{DRYAD_TRAIN}/train_img/sample.png", png(Image.new("RGB", mask.size)))
            archive.writestr(f"{DRYAD_TRAIN}/train_seg_label/sample.png", png(mask))
        with ZipFile(contents) as archive:
            sample, = dryad_samples(archive, 1, [], [])
            self.assertEqual(sample.split, "train")
            self.assertEqual(sample.boxes, ((3, 5, 18, 7),))
            self.assertEqual(sample.challenge_flags, ("reflective",))
            self.assertEqual(sample.mask_member, f"{DRYAD_TRAIN}/train_seg_label/sample.png")
            with self.assertRaisesRegex(ValueError, "only 1 usable pairs"):
                dryad_samples(archive, 2, [], [])

    def test_conflicting_reader_labels_for_identical_photos_are_excluded(self):
        photos = [photo("yuva-eb", None, 1, "same", (("Text 1", (0, 0, 4, 4)),)),
                  photo("yuva-eb", None, 2, "same", (("Text 2", (0, 0, 4, 4)),))]
        exclusions = []

        result = electricity_readings(photos, assign_splits(photos, {}), {}, exclusions)

        self.assertEqual(result, [])
        self.assertEqual([entry["reason"] for entry in exclusions],
                         ["conflicting_exact_duplicate_transcription"] * 2)


if __name__ == "__main__":
    unittest.main()
