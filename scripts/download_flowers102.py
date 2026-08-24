import os
from pathlib import Path
from torchvision.datasets import Flowers102

def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    flowers_root = data_dir / "flowers102"
    flowers_root.mkdir(parents=True, exist_ok=True)
    
    print("Downloading and extracting Oxford Flowers-102 via torchvision...")
    for split in ["train", "val", "test"]:
        print(f"Loading split: {split}...")
        _ = Flowers102(root=str(flowers_root), split=split, download=True)
        
    print("\nDataset successfully set up at", flowers_root)

if __name__ == "__main__":
    main()
