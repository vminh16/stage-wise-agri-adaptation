import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

def generate_stratified_splits(
    manifest_path,
    output_dir,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
):
    """Generate stratified train, val, and test splits from a manifest file.
    
    This implementation uses a pure-Python approach to ensure zero external dependencies,
    making it extremely fast, portable, and robust.
    """
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found at {manifest_path}")

    # Read rows from manifest CSV
    rows = []
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"Manifest file {manifest_path} is empty")

    # Group rows by class label
    class_groups = defaultdict(list)
    for row in rows:
        class_groups[row["label"]].append(row)

    train_rows = []
    val_rows = []
    test_rows = []

    # Initialize a deterministic random number generator
    rng = random.Random(seed)

    for label, items in sorted(class_groups.items()):
        # Sort by path first to ensure deterministic shuffle starting point
        sorted_items = sorted(items, key=lambda x: x["path"])
        
        # Shuffle deterministically
        rng.shuffle(sorted_items)
        
        n = len(sorted_items)
        
        # Calculate split sizes
        n_val = int(round(n * val_ratio))
        n_test = int(round(n * test_ratio))
        
        # Ensure we have at least 1 sample in validation and test if class is large enough (>=3)
        if n >= 3:
            n_val = max(1, n_val)
            n_test = max(1, n_test)
            
        n_train = n - n_val - n_test
        
        # If train count becomes non-positive, adjust allocation
        if n_train <= 0:
            n_train = 1
            remainder = n - n_train
            n_val = remainder // 2
            n_test = remainder - n_val

        # Slice the items into splits
        class_train = sorted_items[:n_train]
        class_val = sorted_items[n_train : n_train + n_val]
        class_test = sorted_items[n_train + n_val :]

        train_rows.extend(class_train)
        val_rows.extend(class_val)
        test_rows.extend(class_test)

    # Helper function to write a split CSV
    def save_split(split_rows, split_name):
        dest_path = output_dir / f"{split_name}.csv"
        # Sort by path for clean and deterministic diffs
        sorted_split = sorted(split_rows, key=lambda x: x["path"])
        
        with open(dest_path, "w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(sorted_split)
        
        print(f"Saved {split_name} split to {dest_path} with {len(sorted_split)} rows.")

    save_split(train_rows, "train")
    save_split(val_rows, "val")
    save_split(test_rows, "test")

def main():
    parser = argparse.ArgumentParser(description="TLU States Dataset Stratified Split Builder")
    parser.add_argument("--manifest", type=str, default="artifacts/tlu_states_manifest.csv", help="Path to manifest CSV")
    parser.add_argument("--output-dir", type=str, default="artifacts/splits", help="Directory to save split CSVs")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    # Verify ratios sum to approximately 1.0
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if not (0.99 <= total_ratio <= 1.01):
        print(f"Error: Split ratios must sum to 1.0, got {total_ratio}", file=sys.stderr)
        sys.exit(1)

    try:
        generate_stratified_splits(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed
        )
        print("Dataset successfully partitioned into stratified splits.")
        
    except Exception as e:
        print(f"Error generating splits: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
