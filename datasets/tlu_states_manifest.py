import argparse
import csv
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

def parse_folder_label(folder_name):
    """Parse a raw folder label into origin and product components."""
    if "-" in folder_name:
        origin, product = folder_name.split("-", 1)
    elif "_" in folder_name:
        origin, product = folder_name.split("_", 1)
    else:
        origin, product = "", folder_name

    return {"label": folder_name, "origin": origin, "product": product}

def build_manifest(images_root):
    """Scan images directory and build a list of image rows with class labels and metadata.
    
    The classes (unique folders) are sorted alphabetically to assign deterministic class_ids.
    """
    images_root = Path(images_root)
    if not images_root.exists():
        raise FileNotFoundError(f"Images directory not found at {images_root}")

    # Gather all subdirectories representing folder-level classes
    class_folders = sorted([p for p in images_root.iterdir() if p.is_dir()])
    
    # Map raw folder names to deterministic class_id
    label_to_id = {folder.name: i for i, folder in enumerate(class_folders)}

    rows = []
    dataset_root = images_root.parent

    for folder in class_folders:
        label = folder.name
        class_id = label_to_id[label]
        info = parse_folder_label(label)
        
        # Scan for image files with valid extensions
        for item in sorted(folder.iterdir()):
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                # Store path relative to dataset_root (e.g. data/tlu-states/)
                try:
                    rel_path = item.relative_to(dataset_root)
                except ValueError:
                    rel_path = item
                
                rows.append({
                    "path": str(rel_path).replace("\\", "/"),  # Normalize to POSIX path for cross-platform compatibility
                    "label": label,
                    "class_id": class_id,
                    "origin": info["origin"],
                    "product": info["product"],
                    "extension": item.suffix.lower()
                })

    return rows

def write_manifest(rows, output_path):
    """Save the manifest rows into a CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    headers = ["path", "label", "class_id", "origin", "product", "extension"]
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description="TLU States Dataset Manifest Builder")
    parser.add_argument("--root", type=str, default="data/tlu-states", help="Path to TLU States dataset root")
    parser.add_argument("--output", type=str, default="artifacts/tlu_states_manifest.csv", help="Path to output manifest CSV")
    args = parser.parse_args()

    root_path = Path(args.root)
    images_root = root_path / "images"
    
    try:
        print(f"Scanning images under: {images_root}")
        rows = build_manifest(images_root)
        print(f"Found {len(rows)} valid agricultural images.")
        
        write_manifest(rows, args.output)
        print(f"Manifest successfully written to: {args.output}")
        
    except Exception as e:
        print(f"Error building manifest: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
