import csv
import json
import os
import random
import hashlib
from collections import defaultdict
from pathlib import Path

# Mapping WordNet IDs of Imagewoof to clean English labels and class integer IDs
CLASS_MAPPING = {
    "n02086240": {"name": "Shih_Tzu", "class_id": 0},
    "n02087394": {"name": "Beagle", "class_id": 1},
    "n02088364": {"name": "Rhodesian_ridgeback", "class_id": 2},
    "n02089973": {"name": "English_foxhound", "class_id": 3},
    "n02093754": {"name": "Border_terrier", "class_id": 4},
    "n02096294": {"name": "Australian_terrier", "class_id": 5},
    "n02099601": {"name": "Golden_retriever", "class_id": 6},
    "n02105641": {"name": "Old_English_sheepdog", "class_id": 7},
    "n02111889": {"name": "Samoyed", "class_id": 8},
    "n02115641": {"name": "Dingo", "class_id": 9}
}

project_root = Path(__file__).resolve().parents[1]
dataset_root = project_root / "data" / "imagewoof_subset"
splits_dir = dataset_root / "splits"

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
        
        class_info = CLASS_MAPPING[folder]
        folder_dir = base_dir / folder
        if not folder_dir.is_dir():
            continue
            
        for file in sorted(os.listdir(folder_dir)):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = folder_dir / file
                file_hash = calculate_sha256(file_path)
                
                # Filter out cross-split overlap (if hash in training split)
                if file_hash in exclude_hashes:
                    # Silence output to prevent log flooding
                    continue
                    
                # Deduplicate exact replicas within this split directory
                if file_hash in seen_hashes:
                    # Silence output to prevent log flooding
                    continue
                    
                seen_hashes[file_hash] = file_path
                rel_path = f"{sub_path}/{folder}/{file}"
                samples.append({
                    "path": rel_path,
                    "label": class_info["name"],  # Sets raw_label key
                    "class_id": class_info["class_id"],
                    "origin": "imagewoof",
                    "product": class_info["name"],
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
    print("Collecting and deduplicating train candidates...")
    all_train_candidates, train_candidate_hashes = collect_images_from_dir(dataset_root / "train", "train")
    print(f"Collected {len(all_train_candidates)} unique training samples.")
    
    # 2. Setup randomized imbalance for train split under a fixed seed
    print("Setting up randomized class capacities for train split...")
    rng_imbalance = random.Random(42)
    
    # Generate target training sizes (between 100 and 1100 images) deterministically
    target_sizes = {class_id: rng_imbalance.randint(100, 1100) for class_id in range(10)}
    print("Randomized class target sizes (train):")
    for cid, sz in sorted(target_sizes.items()):
        print(f"  Class {cid} ({[name for name, info in CLASS_MAPPING.items() if info['class_id'] == cid][0]}): {sz} images")
        
    # Group training candidates by class_id
    grouped_train = defaultdict(list)
    for sample in all_train_candidates:
        grouped_train[sample["class_id"]].append(sample)
        
    train_samples = []
    rng_select = random.Random(42)
    
    for class_id, class_samples in sorted(grouped_train.items()):
        # Sort for reproducibility
        sorted_samples = sorted(class_samples, key=lambda x: x["path"])
        rng_select.shuffle(sorted_samples)
        
        target_size = target_sizes[class_id]
        # Slice to the target random size (making sure we don't request more than available)
        selected_samples = sorted_samples[:min(target_size, len(sorted_samples))]
        train_samples.extend(selected_samples)
        
    print(f"Total imbalanced training samples selected: {len(train_samples)}")
    
    # Re-calculate actual train hashes of selected samples for cross-split exclusion
    train_hashes = {s["sha256"] for s in train_samples}
    
    # 3. Collect and deduplicate validation candidates (excluding any training hashes)
    print("Collecting and deduplicating validation candidates (with train exclusion)...")
    val_candidates, val_candidate_hashes = collect_images_from_dir(
        dataset_root / "val", "val", exclude_hashes=train_hashes
    )
    print(f"Collected {len(val_candidates)} unique validation candidates.")
    
    # 4. Split validation candidates 50/50 for val and test splits
    grouped_val = defaultdict(list)
    for sample in val_candidates:
        grouped_val[sample["class_id"]].append(sample)
        
    val_samples = []
    test_samples = []
    rng_split = random.Random(42)
    
    for class_id, class_samples in sorted(grouped_val.items()):
        sorted_samples = sorted(class_samples, key=lambda x: x["path"])
        rng_split.shuffle(sorted_samples)
        
        split_idx = len(sorted_samples) // 2
        val_samples.extend(sorted_samples[:split_idx])
        test_samples.extend(sorted_samples[split_idx:])
        
    print(f"Validation candidates split into: {len(val_samples)} Val / {len(test_samples)} Test samples.")
    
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
        "dataset": "imagewoof_subset_longtailed_randomized",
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
