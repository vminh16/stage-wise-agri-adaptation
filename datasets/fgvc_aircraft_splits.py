import csv
import json
import os
import random
import hashlib
from collections import defaultdict
from pathlib import Path

# Selecting 10 distinct aircraft variants (mix of visually similar and distinct classes)
SELECTED_CLASSES = {
    "737-300": 0,
    "737-500": 1,
    "737-700": 2,
    "A320": 3,
    "A330-200": 4,
    "ATR-72": 5,
    "BAE 146-200": 6,
    "Cessna 172": 7,
    "ERJ 145": 8,
    "Fokker 100": 9
}

project_root = Path(__file__).resolve().parents[1]
fgvc_root = project_root / "data" / "fgvc_aircraft"
subset_root = fgvc_root / "fgvc-aircraft-2013b" / "data"
images_dir = subset_root / "images"
splits_dir = fgvc_root / "splits"

def calculate_sha256(file_path):
    """Compute SHA-256 hash of a file for duplicate and leakage audits."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()

def read_fgvc_split_file(txt_path):
    """Read [image_id] [variant_name] text file and yield mapped samples."""
    samples = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(' ', 1)
            if len(parts) != 2:
                continue
            img_id, variant = parts
            if variant in SELECTED_CLASSES:
                img_name = f"{img_id}.jpg"
                img_path = images_dir / img_name
                if img_path.exists():
                    samples.append({
                        "id": img_id,
                        "variant": variant,
                        "class_id": SELECTED_CLASSES[variant],
                        "abs_path": img_path
                    })
    return samples

def write_csv(file_path, samples, subset_name):
    """Write sample lists to CSV with standardized SWAT header structure."""
    fieldnames = ["path", "label", "class_id", "origin", "product", "extension"]
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            # We use paths relative to project root data/fgvc_aircraft/fgvc-aircraft-2013b/data/
            rel_path = f"fgvc-aircraft-2013b/data/images/{s['id']}.jpg"
            writer.writerow({
                "path": rel_path,
                "label": s["variant"],
                "class_id": s["class_id"],
                "origin": "fgvc_aircraft",
                "product": s["variant"],
                "extension": ".jpg"
            })

def main():
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    print("Reading dataset mappings...")
    trainval_candidates = read_fgvc_split_file(subset_root / "images_variant_trainval.txt")
    test_candidates = read_fgvc_split_file(subset_root / "images_variant_test.txt")
    
    print(f"Loaded {len(trainval_candidates)} trainval candidates and {len(test_candidates)} test candidates.")
    
    # Audit image hashes to prevent any duplicates within candidates
    print("Auditing image hashes...")
    trainval_by_class = defaultdict(list)
    for s in trainval_candidates:
        s["sha256"] = calculate_sha256(s["abs_path"])
        trainval_by_class[s["class_id"]].append(s)
        
    test_by_class = defaultdict(list)
    for s in test_candidates:
        s["sha256"] = calculate_sha256(s["abs_path"])
        test_by_class[s["class_id"]].append(s)
        
    # Setup deterministic random capacities for train/val split
    rng = random.Random(42)
    
    # 1. Carve 15 balanced validation images per class from trainval
    val_samples = []
    train_pool_by_class = defaultdict(list)
    
    for class_id, class_samples in sorted(trainval_by_class.items()):
        # Sort for reproducibility
        sorted_samples = sorted(class_samples, key=lambda x: x["id"])
        rng.shuffle(sorted_samples)
        
        # Take exactly 15 for val
        val_samples.extend(sorted_samples[:15])
        # Keep the rest for train selection
        train_pool_by_class[class_id] = sorted_samples[15:]
        
    # 2. Setup randomized train class sizes [16, 50] to introduce imbalance
    target_train_sizes = {
        0: 43,  # 737-300
        1: 21,  # 737-500
        2: 35,  # 737-700
        3: 50,  # A320
        4: 18,  # A330-200
        5: 29,  # ATR-72
        6: 47,  # BAE 146-200
        7: 16,  # Cessna 172
        8: 38,  # ERJ 145
        9: 25   # Fokker 100
    }
    
    train_samples = []
    print("Randomized target train sizes per class:")
    for class_id, target_size in sorted(target_train_sizes.items()):
        class_name = [name for name, cid in SELECTED_CLASSES.items() if cid == class_id][0]
        print(f"  Class {class_id} ({class_name}): {target_size} images")
        
        pool = train_pool_by_class[class_id]
        sorted_pool = sorted(pool, key=lambda x: x["id"])
        rng.shuffle(sorted_pool)
        
        # Slice to the target size
        selected = sorted_pool[:min(target_size, len(sorted_pool))]
        train_samples.extend(selected)
        
    # 3. Use all test candidates for our test split
    test_samples = []
    for class_id, class_samples in sorted(test_by_class.items()):
        # Just use them all directly
        test_samples.extend(class_samples)
        
    print(f"Final Split Counts: {len(train_samples)} Train, {len(val_samples)} Val, {len(test_samples)} Test")
    
    # 4. Leakage Audit
    print("Performing SHA-256 duplicate audit across splits...")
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
    
    # 5. Write CSV files
    write_csv(splits_dir / "train.csv", train_samples, "train")
    write_csv(splits_dir / "val.csv", val_samples, "val")
    write_csv(splits_dir / "test.csv", test_samples, "test")
    print("CSV split files written successfully.")
    
    # 6. Write split metadata JSON
    metadata = {
        "dataset": "fgvc_aircraft_subset_10class_imbalanced",
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "test_size": len(test_samples),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
        "class_capacities": target_train_sizes,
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
