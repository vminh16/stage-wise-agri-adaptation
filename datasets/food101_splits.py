import csv
import json
import os
import random
import hashlib
from collections import defaultdict
from pathlib import Path
import torchvision.datasets as dsets

# Selecting 12 most abundant fine-grained/confused classes in Food-101
SELECTED_CLASSES = {
    3: "beef_carpaccio",
    4: "beef_tartare",
    21: "chocolate_cake",
    22: "chocolate_mousse",
    37: "filet_mignon",
    45: "frozen_yogurt",
    58: "ice_cream",
    75: "pho",
    77: "pork_chop",
    81: "ramen",
    93: "steak",
    99: "tuna_tartare"
}

# Target imbalanced train sizes (recreating ImageWoof distribution profile)
TARGET_TRAIN_SIZES = {
    93: 854,   # steak
    58: 754,   # ice_cream
    77: 580,   # pork_chop
    37: 450,   # filet_mignon
    22: 380,   # chocolate_mousse
    81: 350,   # ramen
    99: 320,   # tuna_tartare
    45: 240,   # frozen_yogurt
    4: 210,    # beef_tartare
    21: 200,   # chocolate_cake
    75: 160,   # pho
    3: 125     # beef_carpaccio
}

project_root = Path(__file__).resolve().parents[1]
data_dir = project_root / "data"
food101_root = data_dir / "food101"
splits_dir = food101_root / "splits"

def calculate_sha256(file_path):
    """Compute SHA-256 hash of a file for duplicate and leakage audits."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()

def main():
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading Food-101 splits from torchvision...")
    train_ds = dsets.Food101(root=str(food101_root), split='train', download=False)
    test_ds = dsets.Food101(root=str(food101_root), split='test', download=False)
    
    # Pool all samples from train and test splits
    all_samples = []
    seen_hashes = set()
    duplicate_count = 0
    
    for ds in [train_ds, test_ds]:
        for idx, (path, label) in enumerate(zip(ds._image_files, ds._labels)):
            if label in SELECTED_CLASSES:
                h = calculate_sha256(Path(path))
                if h in seen_hashes:
                    duplicate_count += 1
                    continue
                seen_hashes.add(h)
                
                # Store path relative to project root
                all_samples.append({
                    "abs_path": Path(path),
                    "rel_path": Path(path).relative_to(food101_root).as_posix(),
                    "label": SELECTED_CLASSES[label],
                    "class_id": label,
                    "filename": Path(path).name,
                    "sha256": h
                })
                
    print(f"Filtered out {duplicate_count} duplicate image content replicas.")
                
    # Group samples by class ID
    class_samples = defaultdict(list)
    for s in all_samples:
        class_samples[s["class_id"]].append(s)
        
    print("Selected 12 classes total image counts after deduplication:")
    for cid, name in SELECTED_CLASSES.items():
        print(f"  Class {cid} ({name}): {len(class_samples[cid])} images")
        
    # Setup splits deterministically
    rng = random.Random(42)
    
    train_samples = []
    val_samples = []
    test_samples = []
    
    for cid in sorted(SELECTED_CLASSES.keys()):
        samples = class_samples[cid]
        # Sort by filename to guarantee order is identical across platforms/runs
        sorted_samples = sorted(samples, key=lambda x: x["filename"])
        rng.shuffle(sorted_samples)
        
        # 1. Validation split: exactly 30 balanced samples
        val_split = sorted_samples[:30]
        val_samples.extend(val_split)
        
        # 2. Test split: exactly 60 balanced samples
        test_split = sorted_samples[30:90]
        test_samples.extend(test_split)
        
        # 3. Train split: candidates are the remaining images
        train_pool = sorted_samples[90:]
        
        # Target train size
        target_size = TARGET_TRAIN_SIZES[cid]
        assert len(train_pool) >= target_size, f"Class {cid} does not have enough images for train size {target_size} (available: {len(train_pool)})"
        
        # Shuffle train pool and select target_size samples
        rng.shuffle(train_pool)
        train_split = train_pool[:target_size]
        train_samples.extend(train_split)
        
    print(f"\nFinal Split counts:")
    print(f"  Train: {len(train_samples)}")
    print(f"  Val: {len(val_samples)} (30 per class)")
    print(f"  Test: {len(test_samples)} (60 per class)")
    
    # Audit image hashes to prevent cross-split duplicate leakage
    print("\nAuditing image hashes...")
    train_hashes = {s["sha256"] for s in train_samples}
    val_hashes = {s["sha256"] for s in val_samples}
    test_hashes = {s["sha256"] for s in test_samples}
    
    train_val_overlap = train_hashes.intersection(val_hashes)
    train_test_overlap = train_hashes.intersection(test_hashes)
    val_test_overlap = val_hashes.intersection(test_hashes)
    
    print(f"  Train/Val Overlap: {len(train_val_overlap)} hashes.")
    print(f"  Train/Test Overlap: {len(train_test_overlap)} hashes.")
    print(f"  Val/Test Overlap: {len(val_test_overlap)} hashes.")
    
    assert len(train_val_overlap) == 0, "Security check failed: Train and Val splits overlap!"
    assert len(train_test_overlap) == 0, "Security check failed: Train and Test splits overlap!"
    assert len(val_test_overlap) == 0, "Security check failed: Val and Test splits overlap!"
    print("Zero duplicate leakage confirmed between splits.")
    
    # Map the class IDs to contiguous 0-11 range for classification
    sorted_classes = sorted(SELECTED_CLASSES.keys())
    class_id_mapping = {original: idx for idx, original in enumerate(sorted_classes)}
    
    def write_csv(file_path, samples):
        fieldnames = ["path", "label", "class_id", "origin", "product", "extension"]
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in samples:
                writer.writerow({
                    "path": s["rel_path"],
                    "label": s["label"],
                    "class_id": class_id_mapping[s["class_id"]],
                    "origin": "food101",
                    "product": s["label"],
                    "extension": s["abs_path"].suffix
                })
                
    # Write CSV split files
    write_csv(splits_dir / "train.csv", train_samples)
    write_csv(splits_dir / "val.csv", val_samples)
    write_csv(splits_dir / "test.csv", test_samples)
    print("CSV split files written successfully.")
    
    # Write split metadata JSON
    metadata = {
        "dataset": "food101_subset_12class_imbalanced",
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "test_size": len(test_samples),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
        "class_capacities": {class_id_mapping[cid]: size for cid, size in TARGET_TRAIN_SIZES.items()},
        "train_val_overlap": len(train_val_overlap),
        "train_test_overlap": len(train_test_overlap),
        "val_test_overlap": len(val_test_overlap),
        "excluded_conflicts": 0,
        "seed": 42
    }
    
    with open(splits_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata written to {splits_dir / 'split_metadata.json'}")

if __name__ == "__main__":
    main()
