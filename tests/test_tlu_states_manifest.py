import unittest
import tempfile
from pathlib import Path
import csv
import hashlib
import io
from PIL import Image

from datasets.tlu_states_manifest import (
    parse_folder_label,
    build_manifest,
    write_manifest,
    IMAGE_EXTENSIONS,
    normalize_folder_name
)

class TestTluStatesManifest(unittest.TestCase):
    @staticmethod
    def _image_bytes(color="red"):
        buffer = io.BytesIO()
        Image.new("RGB", (16, 16), color=color).save(buffer, format="PNG")
        return buffer.getvalue()

    def test_normalize_folder_name(self):
        # Verify Chinese names mapping
        self.assertEqual(normalize_folder_name("chinese_apple"), "china_apple")
        self.assertEqual(normalize_folder_name("chinese-orange"), "china-orange")
        # Verify Vietnamese names mapping
        self.assertEqual(normalize_folder_name("vietnamese_grape"), "vietnam_grape")
        self.assertEqual(normalize_folder_name("vietnamese-orange"), "vietnam-orange")
        # Verify non-duplicate names remain unchanged
        self.assertEqual(normalize_folder_name("america_apple"), "america_apple")
        self.assertEqual(normalize_folder_name("china-potato"), "china-potato")

    def test_parse_folder_label_handles_dash_and_underscore(self):
        # Test folder parsing logic for various delimiters
        self.assertEqual(
            parse_folder_label("america_apple"),
            {"label": "america_apple", "origin": "america", "product": "apple"}
        )
        self.assertEqual(
            parse_folder_label("china-potato"),
            {"label": "china-potato", "origin": "china", "product": "potato"}
        )
        self.assertEqual(
            parse_folder_label("single_word"),
            {"label": "single_word", "origin": "single", "product": "word"}
        )
        self.assertEqual(
            parse_folder_label("plain"),
            {"label": "plain", "origin": "", "product": "plain"}
        )

    def test_build_manifest_assigns_class_id_deterministically(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            images_root = root / "images"
            images_root.mkdir(parents=True)

            # Create subdirectories representing folder-level classes in non-alphabetical order
            (images_root / "china-potato").mkdir()
            (images_root / "america_apple").mkdir()
            (images_root / "dalat-strawberry").mkdir()

            # Write some dummy image files and invalid files
            (images_root / "china-potato" / "img1.jpg").write_bytes(self._image_bytes("brown"))
            (images_root / "china-potato" / "video.mov").write_bytes(b"")  # Invalid extension
            (images_root / "america_apple" / "img2.JPEG").write_bytes(self._image_bytes("red"))
            (images_root / "america_apple" / "img3.heic").write_bytes(self._image_bytes("green"))
            (images_root / "dalat-strawberry" / "img4.png").write_bytes(self._image_bytes("pink"))
            (images_root / "dalat-strawberry" / "annotation.txt").write_bytes(b"") # Invalid extension

            # Build manifest rows
            rows = build_manifest(images_root)

            # We expect sorted classes:
            # 0: america_apple (img2.JPEG, img3.heic)
            # 1: china-potato (img1.jpg)
            # 2: dalat-strawberry (img4.png)
            self.assertEqual(len(rows), 4)

            # Check sorting and class IDs
            america_rows = [r for r in rows if r["label"] == "america_apple"]
            self.assertEqual(len(america_rows), 2)
            for r in america_rows:
                self.assertEqual(r["class_id"], 0)
                self.assertEqual(r["origin"], "america")
                self.assertEqual(r["product"], "apple")

            china_rows = [r for r in rows if r["label"] == "china-potato"]
            self.assertEqual(len(china_rows), 1)
            self.assertEqual(china_rows[0]["class_id"], 1)
            self.assertEqual(china_rows[0]["origin"], "china")
            self.assertEqual(china_rows[0]["product"], "potato")
            self.assertEqual(china_rows[0]["extension"], ".jpg")

            dalat_rows = [r for r in rows if r["label"] == "dalat-strawberry"]
            self.assertEqual(len(dalat_rows), 1)
            self.assertEqual(dalat_rows[0]["class_id"], 2)
            self.assertEqual(dalat_rows[0]["origin"], "dalat")
            self.assertEqual(dalat_rows[0]["product"], "strawberry")
            self.assertEqual(dalat_rows[0]["extension"], ".png")

    def test_build_manifest_records_raw_folder_canonical_label_and_content_sha256(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            images_root = root / "images"
            (images_root / "china_apple").mkdir(parents=True)
            (images_root / "chinese_apple").mkdir()

            duplicate_bytes = self._image_bytes("red")
            (images_root / "china_apple" / "a.jpg").write_bytes(duplicate_bytes)
            (images_root / "chinese_apple" / "b.jpg").write_bytes(duplicate_bytes)

            rows = build_manifest(images_root)

            self.assertEqual(len(rows), 2)
            self.assertEqual({row["raw_folder"] for row in rows}, {"china_apple", "chinese_apple"})
            self.assertEqual({row["canonical_label"] for row in rows}, {"china_apple"})
            self.assertEqual({row["label"] for row in rows}, {"china_apple"})
            self.assertEqual({row["class_id"] for row in rows}, {0})
            self.assertEqual(
                {row["content_sha256"] for row in rows},
                {hashlib.sha256(duplicate_bytes).hexdigest()}
            )
            self.assertEqual(len({row["perceptual_dhash"] for row in rows}), 1)
            self.assertTrue(rows[0]["perceptual_dhash"])

    def test_write_manifest_creates_correct_csv(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "manifest.csv"
            dummy_rows = [
                {
                    "path": "images/america_apple/a.jpg",
                    "raw_folder": "america_apple",
                    "canonical_label": "america_apple",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg",
                    "content_sha256": "sha-a",
                    "perceptual_dhash": "dhash-a"
                },
                {
                    "path": "images/china-potato/c.jpg",
                    "raw_folder": "china-potato",
                    "canonical_label": "china-potato",
                    "label": "china-potato",
                    "class_id": 1,
                    "origin": "china",
                    "product": "potato",
                    "extension": ".jpg",
                    "content_sha256": "sha-c",
                    "perceptual_dhash": "dhash-c"
                }
            ]
            write_manifest(dummy_rows, out_file)

            # Read CSV and verify contents
            self.assertTrue(out_file.exists())
            with open(out_file, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                read_rows = list(reader)

            self.assertEqual(len(read_rows), 2)
            self.assertEqual(read_rows[0]["path"], "images/america_apple/a.jpg")
            self.assertEqual(read_rows[0]["raw_folder"], "america_apple")
            self.assertEqual(read_rows[0]["canonical_label"], "america_apple")
            self.assertEqual(read_rows[0]["content_sha256"], "sha-a")
            self.assertEqual(read_rows[0]["perceptual_dhash"], "dhash-a")
            self.assertEqual(int(read_rows[0]["class_id"]), 0)
            self.assertEqual(read_rows[1]["label"], "china-potato")
            self.assertEqual(int(read_rows[1]["class_id"]), 1)

if __name__ == "__main__":
    unittest.main()
