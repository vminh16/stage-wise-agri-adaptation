import os
import urllib.request
import tarfile
import shutil
from pathlib import Path

# URL to Imagenette (Full Size)
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
# Destination paths
project_root = Path(__file__).resolve().parents[1]
data_dir = project_root / "data"
temp_tar = data_dir / "imagenette2.tgz"
target_dir = data_dir / "imagenet_subset"
extracted_dir = data_dir / "imagenette2"

def report_progress(block_num, block_size, total_size):
    read_so_far = block_num * block_size
    if total_size > 0:
        percent = min(100, read_so_far * 100 / total_size)
        print(f"\rDownloading: {percent:.2f}% ({read_so_far / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB)", end="")
    else:
        print(f"\rDownloading: {read_so_far / (1024*1024):.1f} MB", end="")

def main():
    data_dir.mkdir(parents=True, exist_ok=True)
    
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"Target directory {target_dir} already exists and is not empty. Skipping download.")
        return

    print(f"Downloading Imagenette from {URL}...")
    try:
        urllib.request.urlretrieve(URL, temp_tar, reporthook=report_progress)
        print("\nDownload completed successfully.")
    except Exception as e:
        print(f"\nError downloading file: {e}")
        if temp_tar.exists():
            temp_tar.unlink()
        return

    print(f"Extracting {temp_tar.name}...")
    try:
        with tarfile.open(temp_tar, "r:gz") as tar:
            tar.extractall(path=data_dir)
        print("Extraction completed.")
    except Exception as e:
        print(f"Error extracting archive: {e}")
        return
    finally:
        if temp_tar.exists():
            temp_tar.unlink()
            print("Temporary archive file removed.")

    # Rename to generic target_dir name
    if extracted_dir.exists():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        extracted_dir.rename(target_dir)
        print(f"Dataset successfully set up at {target_dir}")
    else:
        print(f"Error: expected extracted folder {extracted_dir} was not found.")

if __name__ == "__main__":
    main()
