import csv
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image

# Automatically register HEIF/HEIC image opener if pillow-heif is installed
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

def default_image_loader(path):
    """Load an image using Pillow and convert it to RGB."""
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")

class TluStatesDataset(Dataset):
    """Agricultural product recognition dataset for TLU States split CSV files."""
    
    def __init__(
        self,
        dataset_root,
        split_csv,
        preprocess=None,
        tokenized_text_prompts=None,
        loader=default_image_loader
    ):
        self.dataset_root = Path(dataset_root)
        self.split_csv = Path(split_csv)
        self.preprocess = preprocess
        self.tokenized_text_prompts = tokenized_text_prompts
        self.loader = loader

        if not self.split_csv.exists():
            raise FileNotFoundError(f"Split CSV file not found at {self.split_csv}")

        # Read samples from CSV
        self.samples = []
        self.targets = []  # Sampler needs self.targets to calculate weights
        
        with open(self.split_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Store class_id as integer
                class_id = int(row["class_id"])
                image_path = self.dataset_root / row["path"]
                
                self.samples.append({
                    "path": image_path,
                    "label": class_id,
                    "raw_label": row["label"],
                    "origin": row["origin"],
                    "product": row["product"],
                    "extension": row["extension"]
                })
                self.targets.append(class_id)
                
        print(f"Loaded {len(self.samples)} samples from {self.split_csv.name}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path = sample["path"]
        label = sample["label"]

        # Load image
        img = self.loader(image_path)
        
        # Apply torchvision/OpenCLIP transforms if provided
        if self.preprocess is not None:
            img = self.preprocess(img)

        # Handle tokenized text prompts for CLIP models
        if self.tokenized_text_prompts is not None:
            # Look up prompts using string or integer key
            key_str = str(label)
            if key_str in self.tokenized_text_prompts:
                tokenized_text = self.tokenized_text_prompts[key_str]
            elif label in self.tokenized_text_prompts:
                tokenized_text = self.tokenized_text_prompts[label]
            else:
                tokenized_text = torch.zeros(1, 1).long()  # Fallback

            # Unpack dictionary structure if it contains the 'all' key (as in SWAT codebase)
            if isinstance(tokenized_text, dict) and "all" in tokenized_text:
                tokenized_text = tokenized_text["all"]

            # If there are multiple prompts, randomly select one (matching SWAT's MyDataset behavior)
            if torch.is_tensor(tokenized_text) and tokenized_text.dim() > 1 and tokenized_text.size(0) > 1:
                random_idx = torch.randint(0, tokenized_text.size(0), (1,))
                tokenized_text = tokenized_text[random_idx].squeeze(0)
        else:
            tokenized_text = torch.zeros(1, 1).long()  # Default dummy text tensor

        source = 1  # Source is dummy 1 representing target data to maintain legacy compatibility

        return img, label, tokenized_text, source
