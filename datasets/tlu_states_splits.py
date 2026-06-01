import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

def calculate_file_sha256(file_path, chunk_size=1024 * 1024):
    """Calculate a file SHA-256 digest without loading it entirely into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

def select_unique_content_rows(rows):
    """Collapse same-label duplicates and exclude hashes with conflicting labels."""
    content_groups = defaultdict(list)
    for row in rows:
        content_hash = row.get("content_sha256", "").strip()
        if not content_hash:
            raise ValueError("Manifest rows must include a non-empty content_sha256 column")
        content_groups[content_hash].append(row)

    selected_rows = []
    same_label_duplicate_rows_collapsed = 0
    label_conflicts = []

    for content_hash, members in sorted(content_groups.items()):
        sorted_members = sorted(members, key=lambda row: row["path"])
        labels = sorted({row["label"] for row in sorted_members})
        if len(labels) > 1:
            label_conflicts.append({
                "content_sha256": content_hash,
                "labels": labels,
                "paths": [row["path"] for row in sorted_members],
            })
            continue

        selected_rows.append(sorted_members[0])
        same_label_duplicate_rows_collapsed += len(sorted_members) - 1

    stats = {
        "original_rows": len(rows),
        "unique_content_groups": len(content_groups),
        "same_label_duplicate_rows_collapsed": same_label_duplicate_rows_collapsed,
        "label_conflict_groups_excluded": len(label_conflicts),
        "label_conflict_rows_excluded": sum(len(group["paths"]) for group in label_conflicts),
        "eligible_unique_rows": len(selected_rows),
        "excluded_label_conflicts": label_conflicts,
    }
    return selected_rows, stats

def build_perceptual_groups(rows, hamming_threshold):
    """Group same-label rows whose dHashes are connected within a Hamming threshold."""
    if hamming_threshold < 0:
        raise ValueError("Perceptual Hamming threshold must be non-negative")

    rows_by_label = defaultdict(list)
    for row in rows:
        perceptual_hash = row.get("perceptual_dhash", "").strip()
        if not perceptual_hash:
            raise ValueError("Manifest rows must include a non-empty perceptual_dhash column")
        try:
            int(perceptual_hash, 16)
        except ValueError as exc:
            raise ValueError(f"Invalid hexadecimal perceptual_dhash: {perceptual_hash}") from exc
        rows_by_label[row["label"]].append(row)

    groups_by_label = defaultdict(list)
    group_sizes = []

    for label, label_rows in sorted(rows_by_label.items()):
        sorted_rows = sorted(label_rows, key=lambda row: row["path"])
        hashes = [int(row["perceptual_dhash"], 16) for row in sorted_rows]
        parents = list(range(len(sorted_rows)))

        def find(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left, right):
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left in range(len(sorted_rows)):
            for right in range(left + 1, len(sorted_rows)):
                if (hashes[left] ^ hashes[right]).bit_count() <= hamming_threshold:
                    union(left, right)

        components = defaultdict(list)
        for index, row in enumerate(sorted_rows):
            components[find(index)].append(row)

        for component_rows in components.values():
            sorted_component = sorted(component_rows, key=lambda row: row["path"])
            group_id = hashlib.sha256(
                f"{label}|{'|'.join(row['path'] for row in sorted_component)}".encode("utf-8")
            ).hexdigest()
            groups_by_label[label].append({
                "group_id": group_id,
                "rows": sorted_component,
            })
            group_sizes.append(len(sorted_component))

    stats = {
        "perceptual_hamming_threshold": hamming_threshold,
        "perceptual_groups": len(group_sizes),
        "perceptual_groups_with_multiple_rows": sum(size > 1 for size in group_sizes),
        "perceptual_grouped_rows": sum(size for size in group_sizes if size > 1),
        "largest_perceptual_group": max(group_sizes, default=0),
    }
    return groups_by_label, stats

def assign_perceptual_groups(groups_by_label, train_ratio, val_ratio, test_ratio, rng):
    """Assign each perceptual group atomically while approximating stratified ratios."""
    split_names = ["train", "val", "test"]
    ratios = {
        "train": train_ratio,
        "val": val_ratio,
        "test": test_ratio,
    }
    split_rows = {split_name: [] for split_name in split_names}
    split_group_ids = {split_name: [] for split_name in split_names}

    for label, groups in sorted(groups_by_label.items()):
        shuffled_groups = sorted(groups, key=lambda group: group["group_id"])
        rng.shuffle(shuffled_groups)
        shuffled_groups.sort(key=lambda group: len(group["rows"]), reverse=True)

        class_size = sum(len(group["rows"]) for group in shuffled_groups)
        targets = {
            split_name: class_size * ratios[split_name]
            for split_name in split_names
        }
        assigned_counts = {split_name: 0 for split_name in split_names}

        for group in shuffled_groups:
            split_name = max(
                split_names,
                key=lambda candidate: (
                    targets[candidate] - assigned_counts[candidate],
                    -len(split_rows[candidate]),
                ),
            )
            split_rows[split_name].extend(group["rows"])
            split_group_ids[split_name].append(group["group_id"])
            assigned_counts[split_name] += len(group["rows"])

    return split_rows, split_group_ids

def calculate_split_overlap(split_rows, field):
    """Calculate pairwise overlap counts for one split-row field."""
    values = {
        split_name: {row[field] for row in rows}
        for split_name, rows in split_rows.items()
    }
    return {
        "train_val": len(values["train"] & values["val"]),
        "train_test": len(values["train"] & values["test"]),
        "val_test": len(values["val"] & values["test"]),
    }

def generate_stratified_splits(
    manifest_path,
    output_dir,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    perceptual_hamming_threshold=1,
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

    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0")

    required_headers = {"path", "label", "content_sha256", "perceptual_dhash"}
    missing_headers = required_headers - set(headers or [])
    if missing_headers:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing_headers)}")

    unique_rows, dedup_stats = select_unique_content_rows(rows)
    if not unique_rows:
        raise ValueError("No eligible rows remain after content deduplication")

    # Initialize a deterministic random number generator
    rng = random.Random(seed)
    perceptual_groups, perceptual_stats = build_perceptual_groups(
        unique_rows,
        hamming_threshold=perceptual_hamming_threshold,
    )
    split_rows, split_group_ids = assign_perceptual_groups(
        perceptual_groups,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        rng=rng,
    )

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

    path_overlap = calculate_split_overlap(split_rows, "path")
    content_hash_overlap = calculate_split_overlap(split_rows, "content_sha256")
    perceptual_group_overlap = {
        "train_val": len(set(split_group_ids["train"]) & set(split_group_ids["val"])),
        "train_test": len(set(split_group_ids["train"]) & set(split_group_ids["test"])),
        "val_test": len(set(split_group_ids["val"]) & set(split_group_ids["test"])),
    }
    if any(path_overlap.values()):
        raise AssertionError(f"Path leakage detected across generated splits: {path_overlap}")
    if any(content_hash_overlap.values()):
        raise AssertionError(f"Content-hash leakage detected across generated splits: {content_hash_overlap}")
    if any(perceptual_group_overlap.values()):
        raise AssertionError(f"Perceptual-group leakage detected across generated splits: {perceptual_group_overlap}")

    for split_name, rows_for_split in split_rows.items():
        save_split(rows_for_split, split_name)

    metadata = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": calculate_file_sha256(manifest_path),
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        **dedup_stats,
        **perceptual_stats,
        "split_rows": {
            split_name: len(rows_for_split)
            for split_name, rows_for_split in split_rows.items()
        },
        "split_class_counts": {
            split_name: dict(sorted(Counter(row["label"] for row in rows_for_split).items()))
            for split_name, rows_for_split in split_rows.items()
        },
        "path_overlap": path_overlap,
        "content_hash_overlap": content_hash_overlap,
        "perceptual_group_overlap": perceptual_group_overlap,
    }
    metadata_path = output_dir / "split_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved split metadata to {metadata_path}.")
    print(
        "Content deduplication summary: "
        f"{dedup_stats['original_rows']} source rows -> "
        f"{dedup_stats['eligible_unique_rows']} eligible unique rows; "
        f"collapsed {dedup_stats['same_label_duplicate_rows_collapsed']} same-label duplicates; "
        f"excluded {dedup_stats['label_conflict_groups_excluded']} conflicting-label groups; "
        f"assigned {perceptual_stats['perceptual_groups']} perceptual groups atomically "
        f"with Hamming threshold {perceptual_hamming_threshold}."
    )

def main():
    parser = argparse.ArgumentParser(description="TLU States Dataset Stratified Split Builder")
    parser.add_argument("--manifest", type=str, default="artifacts/tlu_states_manifest.csv", help="Path to manifest CSV")
    parser.add_argument("--output-dir", type=str, default="artifacts/splits", help="Directory to save split CSVs")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--perceptual-hamming-threshold", type=int, default=1, help="Maximum dHash distance for atomic same-label grouping")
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
            seed=args.seed,
            perceptual_hamming_threshold=args.perceptual_hamming_threshold,
        )
        print("Dataset successfully partitioned into stratified splits.")

    except Exception as e:
        print(f"Error generating splits: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
