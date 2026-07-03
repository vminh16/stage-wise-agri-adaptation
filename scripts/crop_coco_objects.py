import json
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

# 1. Configuration
COCO_ROOT = Path("D:/raw/coco2017")
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "data" / "coco_subset" / "raw"

TARGET_CLASSES = ["car", "motorcycle", "bus", "truck", "dog", "cat", "sheep", "cow", "cup", "bowl"]
MIN_SIZE = 32
MAX_TRAIN_CROPS = 350
MAX_VAL_CROPS = 200

def get_category_mapping(annotations_path):
    """Load category ID to name mapping from COCO metadata."""
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mapping = {cat["id"]: cat["name"] for cat in data["categories"] if cat["name"] in TARGET_CLASSES}
    return mapping

def crop_and_save(json_path, img_dir, split_name, max_crops_per_class, cat_map):
    """Parse COCO JSON, crop bounding boxes, and save images into class folders."""
    print(f"\nProcessing {split_name} split from {json_path.name}...")
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    # Build image ID to image info mapping
    img_map = {img["id"]: img for img in data["images"]}
    
    # Group annotations by category
    cat_annotations = defaultdict(list)
    for ann in data["annotations"]:
        cat_id = ann["category_id"]
        if cat_id in cat_map:
            cat_annotations[cat_id].append(ann)
            
    # Process each class
    for cat_id, cat_name in cat_map.items():
        class_out_dir = OUTPUT_ROOT / split_name / cat_name
        class_out_dir.mkdir(parents=True, exist_ok=True)
        
        anns = cat_annotations[cat_id]
        print(f"  Class '{cat_name}': found {len(anns)} raw annotations. Cropping up to {max_crops_per_class}...")
        
        crop_count = 0
        for ann in anns:
            if crop_count >= max_crops_per_class:
                break
                
            bbox = ann["bbox"] # [x, y, width, height]
            x, y, w, h = bbox
            
            # Filter out too small boxes
            if w < MIN_SIZE or h < MIN_SIZE:
                continue
                
            img_info = img_map[ann["image_id"]]
            img_path = img_dir / img_info["file_name"]
            
            if not img_path.exists():
                continue
                
            try:
                # Open, crop, and save
                with Image.open(img_path) as img:
                    img_rgb = img.convert("RGB")
                    # PIL crop box format: (left, upper, right, lower)
                    crop_box = (int(x), int(y), int(x + w), int(y + h))
                    cropped = img_rgb.crop(crop_box)
                    
                    # Target filename e.g. 000000000139_bbox1502.jpg
                    out_filename = f"{img_path.stem}_bbox{ann['id']}{img_path.suffix}"
                    cropped.save(class_out_dir / out_filename)
                    crop_count += 1
            except Exception as e:
                # Silently ignore minor image loading errors
                continue
                
        print(f"  Class '{cat_name}': successfully saved {crop_count} cropped images.")

def main():
    val_ann_path = COCO_ROOT / "annotations" / "instances_val2017.json"
    train_ann_path = COCO_ROOT / "annotations" / "instances_train2017.json"
    
    if not val_ann_path.exists() or not train_ann_path.exists():
        raise FileNotFoundError("COCO annotation JSONs not found. Verify D:/raw/coco2017 path.")
        
    # Get standard categories mapping from metadata
    cat_map = get_category_mapping(val_ann_path)
    print(f"Loaded category mappings: {cat_map}")
    
    # Crop Train
    crop_and_save(
        json_path=train_ann_path,
        img_dir=COCO_ROOT / "train2017",
        split_name="train",
        max_crops_per_class=MAX_TRAIN_CROPS,
        cat_map=cat_map
    )
    
    # Crop Validation
    crop_and_save(
        json_path=val_ann_path,
        img_dir=COCO_ROOT / "val2017",
        split_name="val",
        max_crops_per_class=MAX_VAL_CROPS,
        cat_map=cat_map
    )
    
    print("\nCropping process finished successfully.")

if __name__ == "__main__":
    main()
