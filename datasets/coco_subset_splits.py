import csv
import json
import os
import random
import hashlib
from collections import defaultdict
from pathlib import Path

# Mapping category names to class integer IDs
CLASS_MAPPING = {
    "car": 0,
    "motorcycle": 1,
    "bus": 2,
    "truck": 3,
    "dog": 4,
    "cat": 5,
    "sheep": 6,
    "cow": 7,
    "cup": 8,
    "bowl": 9
}

project_root = Path(__file__).resolve().parents[1]
raw_root = project_root / "data" / "coco_subset" / "raw"
splits_dir = project_root / "data" / "coco_subset" / "splits"

def calculate_sha256(file_path):
    """Compute SHA-256 for duplicate and leakage audits."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()

def collect_images_from_dir(base_dir, sub_path, exclude_hashes=None):
    """Scan subdirectories, compute SHA-256, filter out duplicates and exclusions."""
    if exclude_hashes is None:
        exclude_hashes = set()
        
    samples = []
    seen_hashes = {}  # sha256 -> file_path
    
    for folder in sorted(os.listdir(base_dir)):
        if folder not in CLASS_MAPPING:
            continue
        
        class_id = CLASS_MAPPING[folder]
        folder_dir = base_dir / folder
        if not folder_dir.is_dir():
            continue
            
        for file in sorted(os.listdir(folder_dir)):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = folder_dir / file
                file_hash = calculate_sha256(file_path)
                
                # Filter out cross-split overlap
                if file_hash in exclude_hashes:
                    continue
                    
                # Deduplicate exact replicas within this split directory
                if file_hash in seen_hashes:
                    continue
                    
                seen_hashes[file_hash] = file_path
                # We store the path relative to data/coco_subset/ (e.g. raw/train/car/...)
                rel_path = f"raw/{sub_path}/{folder}/{file}"
                samples.append({
                    "path": rel_path,
                    "label": folder,
                    "class_id": class_id,
                    "origin": "coco",
                    "product": folder,
                    "extension": file_path.suffix,
                    "abs_path": file_path,
                    "sha256": file_hash
                })
    return samples, set(seen_hashes.keys())

def write_csv(file_path, samples):
    """Write sample lists to CSV with standardized SWAT header structure."""
    fieldnames = ["path", "label", "class_id", "origin", "product", "extension"]
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            writer.writerow({
                "path": s["path"],
                "label": s["label"],
                "class_id": s["class_id"],
                "origin": s["origin"],
                "product": s["product"],
                "extension": s["extension"]
            })

def main():
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Collect and deduplicate train candidates
    print("Collecting and deduplicating train crops...")
    all_train_candidates, train_candidate_hashes = collect_images_from_dir(raw_root / "train", "train")
    print(f"Collected {len(all_train_candidates)} unique training samples.")
    
    # 2. Setup randomized imbalance for train split under a fixed seed [50, 250]
    print("Setting up randomized class capacities for train split...")
    rng_imbalance = random.Random(42)
    
    # Generate target training sizes (between 50 and 250 images) deterministically
    target_sizes = {class_id: rng_imbalance.randint(50, 250) for class_id in range(10)}
    print("Randomized class target sizes (train):")
    for cid, sz in sorted(target_sizes.items()):
        class_name = [name for name, i in CLASS_MAPPING.items() if i == cid][0]
        print(f"  Class {cid} ({class_name}): {sz} images")
        
    # Group training candidates by class_id
    grouped_train = defaultdict(list)
    for sample in all_train_candidates:
        grouped_train[sample["class_id"]].append(sample)
        
    train_samples = []
    rng_select = random.Random(42)
    
    for class_id, class_samples in sorted(grouped_train.items()):
        sorted_samples = sorted(class_samples, key=lambda x: x["path"])
        rng_select.shuffle(sorted_samples)
        
        target_size = target_sizes[class_id]
        selected_samples = sorted_samples[:min(target_size, len(sorted_samples))]
        train_samples.extend(selected_samples)
        
    print(f"Total imbalanced training samples selected: {len(train_samples)}")
    
    # Re-calculate actual train hashes of selected samples for cross-split exclusion
    train_hashes = {s["sha256"] for s in train_samples}
    
    # 3. Collect and deduplicate validation candidates (excluding any training hashes)
    print("Collecting and deduplicating validation crops (with train exclusion)...")
    val_candidates, val_candidate_hashes = collect_images_from_dir(
        raw_root / "val", "val", exclude_hashes=train_hashes
    )
    print(f"Collected {len(val_candidates)} unique validation candidates.")
    
    # 4. Group validation candidates and select exactly 50 Val / 50 Test per class
    grouped_val = defaultdict(list)
    for sample in val_candidates:
        grouped_val[sample["class_id"]].append(sample)
        
    val_samples = []
    test_samples = []
    rng_split = random.Random(42)
    
    for class_id, class_samples in sorted(grouped_val.items()):
        sorted_samples = sorted(class_samples, key=lambda x: x["path"])
        rng_split.shuffle(sorted_samples)
        
        # Verify that we have at least 100 samples
        class_name = [name for name, i in CLASS_MAPPING.items() if i == class_id][0]
        if len(sorted_samples) < 100:
            raise RuntimeError(f"Error: Class '{class_name}' only has {len(sorted_samples)} val crops. Need at least 100.")
            
        val_samples.extend(sorted_samples[:50])
        test_samples.extend(sorted_samples[50:100])
        
    print(f"Validation candidates split into: {len(val_samples)} Val (50 per class) / {len(test_samples)} Test (50 per class) samples.")
    
    # 5. Leakage Audit
    print("Performing SHA-256 duplicate audit across splits...")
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
    
    # 6. Write CSV split files
    write_csv(splits_dir / "train.csv", train_samples)
    write_csv(splits_dir / "val.csv", val_samples)
    write_csv(splits_dir / "test.csv", test_samples)
    print("CSV split files written successfully.")
    
    # 7. Write split metadata JSON
    metadata = {
        "dataset": "coco_crops_imbalanced",
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "test_size": len(test_samples),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
        "class_capacities": target_sizes,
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
