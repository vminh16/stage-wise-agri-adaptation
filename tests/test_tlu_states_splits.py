import unittest
import tempfile
from pathlib import Path
import csv

from datasets.tlu_states_splits import generate_stratified_splits

class TestTluStatesSplits(unittest.TestCase):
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
                        "extension": ".jpg"
                    })
                    
            # Write mock manifest
            headers = ["path", "label", "class_id", "origin", "product", "extension"]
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

if __name__ == "__main__":
    unittest.main()
