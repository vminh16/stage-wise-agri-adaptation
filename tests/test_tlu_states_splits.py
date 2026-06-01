import unittest
import tempfile
from pathlib import Path
import csv
import hashlib
import json

from datasets.tlu_states_splits import generate_stratified_splits

class TestTluStatesSplits(unittest.TestCase):
    @staticmethod
    def _perceptual_hash(value):
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _read_csv_rows(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_generate_stratified_splits_proportion_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)

            # Create a mock manifest file with 40 rows spread across 4 classes
            manifest_path = tmp_root / "manifest.csv"
            output_dir = tmp_root / "splits"

            mock_rows = []
            classes = ["america_apple", "china-potato", "dalat-strawberry", "vietnam_grape"]

            # We will create 10 rows for each class (total 40 rows)
            for class_id, label in enumerate(classes):
                for i in range(10):
                    mock_rows.append({
                        "path": f"images/{label}/img_{i}.jpg",
                        "label": label,
                        "class_id": class_id,
                        "origin": label.split("_")[0] if "_" in label else label.split("-")[0],
                        "product": label.split("_")[1] if "_" in label else label.split("-")[1],
                        "extension": ".jpg",
                        "content_sha256": f"sha-{class_id}-{i}",
                        "perceptual_dhash": self._perceptual_hash(f"{class_id}-{i}"),
                    })

            # Write mock manifest
            headers = [
                "path",
                "label",
                "class_id",
                "origin",
                "product",
                "extension",
                "content_sha256",
                "perceptual_dhash",
            ]
            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                writer.writerows(mock_rows)

            # Generate splits: 70% Train, 15% Val, 15% Test
            # For 40 rows: Train = 28, Val = 6, Test = 6
            generate_stratified_splits(
                manifest_path=manifest_path,
                output_dir=output_dir,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=42
            )

            train_path = output_dir / "train.csv"
            val_path = output_dir / "val.csv"
            # In our function, if test_ratio > 0, we output test.csv too
            test_path = output_dir / "test.csv"

            self.assertTrue(train_path.exists())
            self.assertTrue(val_path.exists())
            self.assertTrue(test_path.exists())

            # Read files and verify row counts
            def read_csv_paths(csv_path):
                with open(csv_path, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    return [row["path"] for row in reader]

            train_paths = read_csv_paths(train_path)
            val_paths = read_csv_paths(val_path)
            test_paths = read_csv_paths(test_path)

            # Verify sizes are close to proportional target (Train=28, Val=6, Test=6)
            self.assertAlmostEqual(len(train_paths), 28, delta=4)
            self.assertAlmostEqual(len(val_paths), 6, delta=2)
            self.assertAlmostEqual(len(test_paths), 6, delta=2)
            self.assertLessEqual(abs(len(val_paths) - len(test_paths)), 1)

            # Verify no overlaps (disjoint sets)
            train_set = set(train_paths)
            val_set = set(val_paths)
            test_set = set(test_paths)

            self.assertEqual(len(train_set.intersection(val_set)), 0)
            self.assertEqual(len(train_set.intersection(test_set)), 0)
            self.assertEqual(len(val_set.intersection(test_set)), 0)

            # Verify stratification (every class should be represented in train, val, test)
            def read_csv_labels(csv_path):
                with open(csv_path, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    return [row["label"] for row in reader]

            train_labels = read_csv_labels(train_path)
            val_labels = read_csv_labels(val_path)
            test_labels = read_csv_labels(test_path)

            # Check unique classes in train (must contain all 4 classes)
            self.assertEqual(len(set(train_labels)), 4)
            self.assertEqual(len(set(val_labels)), 4)
            self.assertEqual(len(set(test_labels)), 4)

    def test_generate_stratified_splits_deduplicates_hashes_and_excludes_label_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            manifest_path = tmp_root / "manifest.csv"
            output_dir = tmp_root / "splits"
            headers = [
                "path",
                "label",
                "class_id",
                "origin",
                "product",
                "extension",
                "content_sha256",
                "perceptual_dhash",
            ]

            mock_rows = []
            for class_id, label in enumerate(["america_apple", "china-potato"]):
                for index in range(6):
                    mock_rows.append({
                        "path": f"images/{label}/img_{index}.jpg",
                        "label": label,
                        "class_id": class_id,
                        "origin": label.split("_")[0] if "_" in label else label.split("-")[0],
                        "product": label.split("_")[1] if "_" in label else label.split("-")[1],
                        "extension": ".jpg",
                        "content_sha256": f"sha-{class_id}-{index}",
                        "perceptual_dhash": self._perceptual_hash(f"{class_id}-{index}"),
                    })

            mock_rows.extend([
                {
                    "path": "images/alias_apple/duplicate.jpg",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg",
                    "content_sha256": "sha-0-0",
                    "perceptual_dhash": self._perceptual_hash("0-0"),
                },
                {
                    "path": "images/america_apple/conflict.jpg",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg",
                    "content_sha256": "sha-conflict",
                    "perceptual_dhash": "ffffffffffffffff",
                },
                {
                    "path": "images/china-potato/conflict.jpg",
                    "label": "china-potato",
                    "class_id": 1,
                    "origin": "china",
                    "product": "potato",
                    "extension": ".jpg",
                    "content_sha256": "sha-conflict",
                    "perceptual_dhash": "ffffffffffffffff",
                },
            ])

            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                writer.writerows(mock_rows)

            generate_stratified_splits(manifest_path=manifest_path, output_dir=output_dir, seed=42)

            split_rows = {
                split: self._read_csv_rows(output_dir / f"{split}.csv")
                for split in ["train", "val", "test"]
            }
            all_rows = [row for rows in split_rows.values() for row in rows]
            all_hashes = [row["content_sha256"] for row in all_rows]

            self.assertEqual(len(all_rows), 12)
            self.assertEqual(all_hashes.count("sha-0-0"), 1)
            self.assertNotIn("sha-conflict", all_hashes)
            self.assertEqual(
                set(row["content_sha256"] for row in split_rows["train"])
                & set(row["content_sha256"] for row in split_rows["val"]),
                set()
            )
            self.assertEqual(
                set(row["content_sha256"] for row in split_rows["train"])
                & set(row["content_sha256"] for row in split_rows["test"]),
                set()
            )
            self.assertEqual(
                set(row["content_sha256"] for row in split_rows["val"])
                & set(row["content_sha256"] for row in split_rows["test"]),
                set()
            )

            metadata = json.loads((output_dir / "split_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["original_rows"], 15)
            self.assertEqual(metadata["unique_content_groups"], 13)
            self.assertEqual(metadata["same_label_duplicate_rows_collapsed"], 1)
            self.assertEqual(metadata["label_conflict_groups_excluded"], 1)
            self.assertEqual(metadata["label_conflict_rows_excluded"], 2)
            self.assertEqual(metadata["eligible_unique_rows"], 12)
            self.assertEqual(metadata["content_hash_overlap"], {
                "train_val": 0,
                "train_test": 0,
                "val_test": 0,
            })

    def test_generate_stratified_splits_keeps_close_perceptual_hashes_together(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            manifest_path = tmp_root / "manifest.csv"
            output_dir = tmp_root / "splits"
            headers = [
                "path",
                "label",
                "class_id",
                "origin",
                "product",
                "extension",
                "content_sha256",
                "perceptual_dhash",
            ]

            mock_rows = []
            for index in range(8):
                mock_rows.append({
                    "path": f"images/america_apple/img_{index}.jpg",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg",
                    "content_sha256": f"sha-apple-{index}",
                    "perceptual_dhash": self._perceptual_hash(f"apple-{index}"),
                })
            mock_rows.extend([
                {
                    "path": "images/america_apple/near_a.jpg",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg",
                    "content_sha256": "sha-near-a",
                    "perceptual_dhash": "f000000000000000",
                },
                {
                    "path": "images/america_apple/near_b.jpg",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg",
                    "content_sha256": "sha-near-b",
                    "perceptual_dhash": "f000000000000001",
                },
            ])

            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                writer.writerows(mock_rows)

            generate_stratified_splits(manifest_path=manifest_path, output_dir=output_dir, seed=42)

            split_rows = {
                split: self._read_csv_rows(output_dir / f"{split}.csv")
                for split in ["train", "val", "test"]
            }
            path_to_split = {
                row["path"]: split
                for split, rows in split_rows.items()
                for row in rows
            }
            self.assertEqual(len(path_to_split), 10)
            self.assertEqual(
                path_to_split["images/america_apple/near_a.jpg"],
                path_to_split["images/america_apple/near_b.jpg"],
            )

            metadata = json.loads((output_dir / "split_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["perceptual_hamming_threshold"], 1)
            self.assertEqual(metadata["perceptual_group_overlap"], {
                "train_val": 0,
                "train_test": 0,
                "val_test": 0,
            })

    def test_generate_stratified_splits_rejects_manifest_without_content_hash(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            manifest_path = tmp_root / "manifest.csv"
            output_dir = tmp_root / "splits"

            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["path", "label"])
                writer.writeheader()
                writer.writerow({"path": "images/a.jpg", "label": "apple"})

            with self.assertRaisesRegex(ValueError, "content_sha256"):
                generate_stratified_splits(manifest_path=manifest_path, output_dir=output_dir)

if __name__ == "__main__":
    unittest.main()
