import tempfile
import unittest
from pathlib import Path

from research.agri_recognition.eda.dataset_audit import (
    IMAGE_EXTENSIONS,
    audit_dataset,
    parse_folder_label,
)


class TluStatesEdaTests(unittest.TestCase):
    def test_parse_folder_label_supports_dash_and_underscore(self):
        self.assertEqual(
            parse_folder_label("america_apple"),
            {"label": "america_apple", "origin": "america", "product": "apple"},
        )
        self.assertEqual(
            parse_folder_label("china-potato"),
            {"label": "china-potato", "origin": "china", "product": "potato"},
        )

    def test_audit_counts_images_xml_and_non_image_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images" / "america_apple").mkdir(parents=True)
            (root / "images" / "china-potato").mkdir(parents=True)
            (root / "annotations" / "america_apple").mkdir(parents=True)
            (root / "compositional-split-natural").mkdir(parents=True)

            (root / "images" / "america_apple" / "a.jpg").write_bytes(b"")
            (root / "images" / "america_apple" / "b.jpeg").write_bytes(b"")
            (root / "images" / "america_apple" / "note.txt").write_text("0 0.5 0.5 1 1\n")
            (root / "images" / "china-potato" / "c.HEIC").write_bytes(b"")
            (root / "images" / "china-potato" / "clip.mov").write_bytes(b"")
            (root / "annotations" / "america_apple" / "a.xml").write_text("<annotation />")
            (root / "compositional-split-natural" / "train_pairs.txt").write_text(
                "america apple\nchina potato\n"
            )

            summary = audit_dataset(root)

        self.assertEqual(summary["total_image_files"], 3)
        self.assertEqual(summary["total_xml_files"], 1)
        self.assertEqual(summary["extension_counts"][".jpg"], 1)
        self.assertEqual(summary["extension_counts"][".jpeg"], 1)
        self.assertEqual(summary["extension_counts"][".heic"], 1)
        self.assertEqual(summary["folder_count"], 2)
        self.assertEqual(summary["product_counts"]["apple"], 2)
        self.assertEqual(summary["product_counts"]["potato"], 1)
        self.assertEqual(summary["folder_rows"][0]["label"], "america_apple")
        self.assertEqual(summary["known_split_pairs"]["train_pairs.txt"], ["america apple", "china potato"])
        self.assertIn(".heic", IMAGE_EXTENSIONS)


if __name__ == "__main__":
    unittest.main()
