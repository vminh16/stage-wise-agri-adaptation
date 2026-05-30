import unittest
import tempfile
from pathlib import Path
import csv
import torch
from torchvision import transforms
from PIL import Image

from datasets.tlu_states_dataset import TluStatesDataset

class TestTluStatesDataset(unittest.TestCase):
    def test_tlu_states_dataset_loading_and_getitem(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            
            # Create dummy images folder
            images_dir = tmp_root / "images" / "america_apple"
            images_dir.mkdir(parents=True)
            
            # Create a real small dummy image so PIL can load it
            dummy_img = Image.new("RGB", (100, 100), color="red")
            dummy_img_path = images_dir / "img1.jpg"
            dummy_img.save(dummy_img_path)
            
            # Create split CSV mock
            split_csv = tmp_root / "train.csv"
            headers = ["path", "label", "class_id", "origin", "product", "extension"]
            mock_rows = [
                {
                    "path": "images/america_apple/img1.jpg",
                    "label": "america_apple",
                    "class_id": 0,
                    "origin": "america",
                    "product": "apple",
                    "extension": ".jpg"
                }
            ]
            with open(split_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                writer.writerows(mock_rows)
                
            # Define simple transforms
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ])
            
            # Mock tokenized_text_prompts dict
            mock_tokenized_prompts = {
                "0": torch.ones(3, 77).long()  # 3 prompts of length 77
            }
            
            # Initialize dataset
            dataset = TluStatesDataset(
                dataset_root=tmp_root,
                split_csv=split_csv,
                preprocess=preprocess,
                tokenized_text_prompts=mock_tokenized_prompts
            )
            
            self.assertEqual(len(dataset), 1)
            
            # Retrieve item
            img, label, tokenized_text, source = dataset[0]
            
            # Assert image tensor shape (3, 224, 224)
            self.assertEqual(img.shape, (3, 224, 224))
            # Assert label is class_id integer
            self.assertEqual(label, 0)
            # Assert tokenized text has correct prompt length (77)
            self.assertEqual(tokenized_text.shape, (77,))
            # Assert source is dummy 1
            self.assertEqual(source, 1)

    def test_dataset_handles_missing_text_prompts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            images_dir = tmp_root / "images" / "china-potato"
            images_dir.mkdir(parents=True)
            
            dummy_img = Image.new("RGB", (100, 100), color="blue")
            dummy_img_path = images_dir / "c.jpg"
            dummy_img.save(dummy_img_path)
            
            split_csv = tmp_root / "val.csv"
            headers = ["path", "label", "class_id", "origin", "product", "extension"]
            mock_rows = [
                {
                    "path": "images/china-potato/c.jpg",
                    "label": "china-potato",
                    "class_id": 5,
                    "origin": "china",
                    "product": "potato",
                    "extension": ".jpg"
                }
            ]
            with open(split_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                writer.writerows(mock_rows)
                
            dataset = TluStatesDataset(
                dataset_root=tmp_root,
                split_csv=split_csv,
                preprocess=None
            )
            
            self.assertEqual(len(dataset), 1)
            img, label, tokenized_text, source = dataset[0]
            
            # Image is PIL Image since preprocess is None
            self.assertIsInstance(img, Image.Image)
            self.assertEqual(label, 5)
            # Tokenized text is dummy tensor (1, 1) since no tokenized_text_prompts supplied
            self.assertEqual(tokenized_text.shape, (1, 1))
            self.assertEqual(source, 1)

if __name__ == "__main__":
    unittest.main()
