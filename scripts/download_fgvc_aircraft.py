import os
from pathlib import Path
from torchvision.datasets import FGVCAircraft

def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    aircraft_root = data_dir / "fgvc_aircraft"
    aircraft_root.mkdir(parents=True, exist_ok=True)
    
    print("Downloading and extracting FGVC-Aircraft via torchvision...")
    # This automatically downloads and extracts trainval and test splits
    for split in ["trainval", "test"]:
        print(f"Loading split: {split}...")
        _ = FGVCAircraft(root=str(aircraft_root), split=split, annotation_level="variant", download=True)
        
    print("\nDataset successfully set up at", aircraft_root)

if __name__ == "__main__":
    main()
