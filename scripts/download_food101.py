import os
from pathlib import Path
from torchvision.datasets import Food101

def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    food101_root = data_dir / "food101"
    food101_root.mkdir(parents=True, exist_ok=True)
    
    print("Downloading and extracting Food-101 via torchvision...")
    for split in ["train", "test"]:
        print(f"Loading split: {split}...")
        _ = Food101(root=str(food101_root), split=split, download=True)
        
    print("\nDataset successfully set up at", food101_root)

if __name__ == "__main__":
    main()
