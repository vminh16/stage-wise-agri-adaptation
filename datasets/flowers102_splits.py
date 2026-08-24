import csv
import json
import os
import random
import hashlib
from collections import defaultdict
from pathlib import Path
import torchvision.datasets as dsets

# Selecting 12 most abundant classes in Oxford Flowers-102
SELECTED_CLASSES = {
    50: "petunia",
    76: "passion flower",
    45: "wallflower",
    72: "water lily",
    88: "watercress",
    73: "rose",
    80: "frangipani",
    93: "foxglove",
    87: "cyclamen",
    77: "lotus",
    82: "hibiscus",
    42: "sword lily"
}

project_root = Path(__file__).resolve().parents[1]
data_dir = project_root / "data"
flowers_root = data_dir / "flowers102"
splits_dir = flowers_root / "splits"

def calculate_sha256(file_path):
    """Compute SHA-256 hash of a file for duplicate and leakage audits."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()

def main():
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading Flowers-102 splits from torchvision...")
    train_ds = dsets.Flowers102(root=str(flowers_root), split='train', download=False)
    val_ds = dsets.Flowers102(root=str(flowers_root), split='val', download=False)
    test_ds = dsets.Flowers102(root=str(flowers_root), split='test', download=False)
    
    # Pool all samples from all three torchvision splits and deduplicate by SHA-256
    all_samples = []
    seen_hashes = set()
    duplicate_count = 0
    
    for ds in [train_ds, val_ds, test_ds]:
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
                    "rel_path": Path(path).relative_to(flowers_root).as_posix(),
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
    target_train_sizes = {}
    
    for cid in sorted(SELECTED_CLASSES.keys()):
        samples = class_samples[cid]
        # Sort by filename to guarantee order is identical across platforms/runs
        sorted_samples = sorted(samples, key=lambda x: x["filename"])
        rng.shuffle(sorted_samples)
        
        # 1. Validation split: exactly 20 balanced samples
        val_split = sorted_samples[:20]
        val_samples.extend(val_split)
        
        # 2. Test split: exactly 40 balanced samples
        test_split = sorted_samples[20:60]
        test_samples.extend(test_split)
        
        # 3. Train split: candidates are the remaining images
        train_pool = sorted_samples[60:]
        
        # Target train size is randomly sampled in [70, min(remaining, 100)]
        max_train = min(len(train_pool), 100)
        target_size = rng.randint(70, max_train)
        target_train_sizes[cid] = target_size
        
        # Shuffle train pool and select target_size samples
        rng.shuffle(train_pool)
        train_split = train_pool[:target_size]
        train_samples.extend(train_split)
        
    print(f"\nFinal Split counts:")
    print(f"  Train: {len(train_samples)}")
    print(f"  Val: {len(val_samples)} (20 per class)")
    print(f"  Test: {len(test_samples)} (40 per class)")
    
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
                    "origin": "flowers102",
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
        "dataset": "flowers102_subset_12class_imbalanced",
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "test_size": len(test_samples),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
        "class_capacities": {class_id_mapping[cid]: size for cid, size in target_train_sizes.items()},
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
