import argparse
import csv
import json
from collections import Counter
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


def _count_files_by_extension(files):
    counts = Counter()
    for file_path in files:
        counts[file_path.suffix.lower()] += 1
    return dict(sorted(counts.items()))


def _read_split_pairs(split_root):
    pairs = {}
    if not split_root.exists():
        return pairs

    for pair_file in sorted(split_root.glob("*_pairs.txt")):
        lines = [
            line.strip()
            for line in pair_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pairs[pair_file.name] = lines
    return pairs


def audit_dataset(root):
    root = Path(root)
    images_root = root / "images"
    annotations_root = root / "annotations"
    split_root = root / "compositional-split-natural"

    if not images_root.exists():
        raise FileNotFoundError(f"Missing images directory: {images_root}")

    all_files = [path for path in root.rglob("*") if path.is_file()]
    image_files = [path for path in all_files if path.suffix.lower() in IMAGE_EXTENSIONS]
    xml_files = [path for path in all_files if path.suffix.lower() == ".xml"]

    folder_rows = []
    product_counts = Counter()
    origin_counts = Counter()

    for folder in sorted(path for path in images_root.iterdir() if path.is_dir()):
        files = [path for path in folder.iterdir() if path.is_file()]
        folder_image_files = [path for path in files if path.suffix.lower() in IMAGE_EXTENSIONS]
        folder_txt_files = [path for path in files if path.suffix.lower() == ".txt"]
        label_info = parse_folder_label(folder.name)

        annotation_dir = annotations_root / folder.name
        annotation_xml_files = (
            [path for path in annotation_dir.glob("*.xml") if path.is_file()]
            if annotation_dir.exists()
            else []
        )

        product_counts[label_info["product"]] += len(folder_image_files)
        origin_counts[label_info["origin"]] += len(folder_image_files)

        folder_rows.append(
            {
                "label": label_info["label"],
                "origin": label_info["origin"],
                "product": label_info["product"],
                "total_files": len(files),
                "image_files": len(folder_image_files),
                "txt_files": len(folder_txt_files),
                "annotation_xml_files": len(annotation_xml_files),
            }
        )

    return {
        "root": str(root),
        "folder_count": len(folder_rows),
        "total_files": len(all_files),
        "total_image_files": len(image_files),
        "total_xml_files": len(xml_files),
        "extension_counts": _count_files_by_extension(all_files),
        "product_counts": dict(sorted(product_counts.items())),
        "origin_counts": dict(sorted(origin_counts.items())),
        "folder_rows": folder_rows,
        "known_split_pairs": _read_split_pairs(split_root),
    }


def write_outputs(summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "folder_class_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "origin",
                "product",
                "total_files",
                "image_files",
                "txt_files",
                "annotation_xml_files",
            ],
        )
        writer.writeheader()
        writer.writerows(summary["folder_rows"])

    with (output_dir / "product_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["product", "image_files"])
        writer.writeheader()
        for product, count in summary["product_counts"].items():
            writer.writerow({"product": product, "image_files": count})

    with (output_dir / "extension_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["extension", "files"])
        writer.writeheader()
        for extension, count in summary["extension_counts"].items():
            writer.writerow({"extension": extension, "files": count})

    markdown = _summary_to_markdown(summary)
    (output_dir / "audit_summary.md").write_text(markdown, encoding="utf-8")


def _summary_to_markdown(summary):
    lines = [
        "# TLU States Dataset Audit",
        "",
        "## Overview",
        "",
        f"- Root: `{summary['root']}`",
        f"- Folder classes: {summary['folder_count']}",
        f"- Total files: {summary['total_files']}",
        f"- Image files: {summary['total_image_files']}",
        f"- XML annotation files: {summary['total_xml_files']}",
        "",
        "## Product-Level Counts",
        "",
        "| Product | Image files |",
        "| --- | ---: |",
    ]

    for product, count in summary["product_counts"].items():
        lines.append(f"| {product} | {count} |")

    lines.extend(
        [
            "",
            "## Folder Classes",
            "",
            "| Label | Origin | Product | Images | TXT | XML annotations |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )

    for row in summary["folder_rows"]:
        lines.append(
            "| {label} | {origin} | {product} | {image_files} | {txt_files} | {annotation_xml_files} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## File Extensions",
            "",
            "| Extension | Files |",
            "| --- | ---: |",
        ]
    )
    for extension, count in summary["extension_counts"].items():
        extension_label = extension if extension else "(none)"
        lines.append(f"| {extension_label} | {count} |")

    lines.extend(
        [
            "",
            "## Existing Pair Split Files",
            "",
        ]
    )
    for split_name, pairs in summary["known_split_pairs"].items():
        lines.append(f"- `{split_name}`: {', '.join(pairs)}")

    lines.extend(
        [
            "",
            "## Research Decision",
            "",
            "The main training label should be the raw folder label. Product-level labels are useful for analysis and ablation, but not the primary label for Stage 1.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Audit the TLU States agricultural dataset.")
    parser.add_argument("--root", type=Path, default=Path("data/tlu-states"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("research/agri_recognition/eda/outputs"),
    )
    args = parser.parse_args()

    summary = audit_dataset(args.root)
    write_outputs(summary, args.output_dir)

    print(f"folder_classes: {summary['folder_count']}")
    print(f"total_images: {summary['total_image_files']}")
    print(f"xml_annotations: {summary['total_xml_files']}")
    print(f"outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
