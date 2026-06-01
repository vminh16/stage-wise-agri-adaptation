import argparse
import csv
import hashlib
import sys
from pathlib import Path
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}
MANIFEST_HEADERS = [
    "path",
    "raw_folder",
    "canonical_label",
    "label",
    "class_id",
    "origin",
    "product",
    "extension",
    "content_sha256",
    "perceptual_dhash",
]

def calculate_sha256(file_path, chunk_size=1024 * 1024):
    """Calculate a file SHA-256 digest without loading the entire file into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

def calculate_perceptual_dhash(file_path):
    """Calculate a 64-bit difference hash for conservative near-duplicate grouping."""
    with Image.open(file_path) as image:
        grayscale = ImageOps.exif_transpose(image).convert("L").resize(
            (9, 8),
            Image.Resampling.LANCZOS,
        )
        pixels = grayscale.tobytes()

    bits = 0
    for y in range(8):
        row_offset = y * 9
        for x in range(8):
            bits = (bits << 1) | (pixels[row_offset + x] > pixels[row_offset + x + 1])
    return f"{bits:016x}"

def normalize_folder_name(folder_name):
    """Normalize duplicate labels like chinese/china and vietnamese/vietnam."""
    name = folder_name.lower()
    # Normalize chinese to china
    if name.startswith("chinese_"):
        return "china_" + folder_name[8:]
    elif name.startswith("chinese-"):
        return "china-" + folder_name[8:]
    # Normalize vietnamese to vietnam
    if name.startswith("vietnamese_"):
        return "vietnam_" + folder_name[11:]
    elif name.startswith("vietnamese-"):
        return "vietnam-" + folder_name[11:]
    return folder_name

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

    The classes (unique folders) are normalized and sorted alphabetically to assign deterministic class_ids.
    """
    images_root = Path(images_root)
    if not images_root.exists():
        raise FileNotFoundError(f"Images directory not found at {images_root}")

    # Gather all subdirectories representing folder-level classes
    class_folders = sorted([p for p in images_root.iterdir() if p.is_dir()])

    # Determine the unique normalized labels and sort them to assign deterministic class_ids
    unique_normalized_labels = sorted(list(set(normalize_folder_name(p.name) for p in class_folders)))

    # Map normalized labels to deterministic class_id
    label_to_id = {label: i for i, label in enumerate(unique_normalized_labels)}

    rows = []
    dataset_root = images_root.parent

    for folder in class_folders:
        normalized_label = normalize_folder_name(folder.name)
        class_id = label_to_id[normalized_label]
        info = parse_folder_label(normalized_label)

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
                    "raw_folder": folder.name,
                    "canonical_label": normalized_label,
                    "label": normalized_label,
                    "class_id": class_id,
                    "origin": info["origin"],
                    "product": info["product"],
                    "extension": item.suffix.lower(),
                    "content_sha256": calculate_sha256(item),
                    "perceptual_dhash": calculate_perceptual_dhash(item),
                })

    return rows

def write_manifest(rows, output_path):
    """Save the manifest rows into a CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_HEADERS)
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
