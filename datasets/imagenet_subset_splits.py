import csv
import json
import os
import random
import hashlib
from collections import defaultdict
from pathlib import Path

# Mapping WordNet IDs of Imagenette to clean English labels and class integer IDs
CLASS_MAPPING = {
    "n01440764": {"name": "tench", "class_id": 0},
    "n02102040": {"name": "English_springer", "class_id": 1},
    "n02979186": {"name": "cassette_player", "class_id": 2},
    "n03000684": {"name": "chain_saw", "class_id": 3},
    "n03028079": {"name": "church", "class_id": 4},
    "n03394916": {"name": "French_horn", "class_id": 5},
    "n03417042": {"name": "garbage_truck", "class_id": 6},
    "n03425413": {"name": "gas_pump", "class_id": 7},
    "n03445777": {"name": "golf_ball", "class_id": 8},
    "n03888257": {"name": "parachute", "class_id": 9}
}

project_root = Path(__file__).resolve().parents[1]
dataset_root = project_root / "data" / "imagenet_subset"
splits_dir = dataset_root / "splits"

def calculate_sha256(file_path):
    """Compute SHA-256 for duplicate and leakage audits."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()

def collect_images_from_dir(base_dir, sub_path):
    """Scan subdirectories of base_dir and yield sample dictionaries."""
    samples = []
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
                rel_path = f"{sub_path}/{folder}/{file}"
                samples.append({
                    "path": rel_path,
                    "label": class_info["name"],  # Sets raw_label key
                    "class_id": class_info["class_id"],
                    "origin": "imagenet",
                    "product": class_info["name"],
                    "extension": file_path.suffix,
                    "abs_path": file_path
                })
    return samples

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
    
    print("Collecting train samples...")
    train_samples = collect_images_from_dir(dataset_root / "train", "train")
    print(f"Collected {len(train_samples)} training samples.")
    
    print("Collecting validation/test candidate samples...")
    val_candidates = collect_images_from_dir(dataset_root / "val", "val")
    print(f"Collected {len(val_candidates)} validation candidates.")
    
    # Deterministic Stratified Split: Group candidate samples by class_id
    grouped_candidates = defaultdict(list)
    for sample in val_candidates:
        grouped_candidates[sample["class_id"]].append(sample)
        
    val_samples = []
    test_samples = []
    
    # Shuffle and split 50/50 for each class
    rng = random.Random(42)
    for class_id, class_samples in sorted(grouped_candidates.items()):
        # Sort first for reproducibility
        sorted_samples = sorted(class_samples, key=lambda x: x["path"])
        rng.shuffle(sorted_samples)
        
        split_idx = len(sorted_samples) // 2
        val_samples.extend(sorted_samples[:split_idx])
        test_samples.extend(sorted_samples[split_idx:])
        
    print(f"Split validation candidates into: {len(val_samples)} Val / {len(test_samples)} Test samples.")
    
    # Leakage Audit: compute and verify SHA-256 unique sets
    print("Performing SHA-256 duplicate audit across splits...")
    train_hashes = {calculate_sha256(s["abs_path"]) for s in train_samples}
    val_hashes = {calculate_sha256(s["abs_path"]) for s in val_samples}
    test_hashes = {calculate_sha256(s["abs_path"]) for s in test_samples}
    
    train_val_overlap = train_hashes.intersection(val_hashes)
    train_test_overlap = train_hashes.intersection(test_hashes)
    val_test_overlap = val_hashes.intersection(test_hashes)
    
    print(f"Train/Val Overlap: {len(train_val_overlap)} hashes.")
    print(f"Train/Test Overlap: {len(train_test_overlap)} hashes.")
    print(f"Val/Test Overlap: {len(val_test_overlap)} hashes.")
    
    assert len(train_val_overlap) == 0, "Security check failed: Train and Val splits overlap!"
    assert len(train_test_overlap) == 0, "Security check failed: Train and Test splits overlap!"
    assert len(val_test_overlap) == 0, "Security check failed: Val and Test splits overlap!"
    print("Zero duplicate leakage confirmed between splits.")
    
    # Write CSV split files
    write_csv(splits_dir / "train.csv", train_samples)
    write_csv(splits_dir / "val.csv", val_samples)
    write_csv(splits_dir / "test.csv", test_samples)
    print("CSV split files written successfully.")
    
    # Write split metadata JSON
    metadata = {
        "dataset": "imagenet_subset_imagenette",
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "test_size": len(test_samples),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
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
