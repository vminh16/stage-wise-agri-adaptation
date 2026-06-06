import unittest
import tempfile
from pathlib import Path

import torch
from PIL import Image

from utils.resnet50 import (
    RESNET50_MODEL_NAME,
    ResNet50ImageLoader,
    create_resnet50_encoder,
    create_resnet50_eval_transform,
    load_resnet50_image,
    split_resnet50_muon_params,
)


class TestResNet50Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = create_resnet50_encoder(pretrained=False)

    def test_model_name_is_locked(self):
        self.assertEqual(
            RESNET50_MODEL_NAME,
            "torchvision_resnet50_imagenet1k_v2",
        )

    def test_encoder_returns_2048_dimensional_embedding(self):
        self.encoder.eval()
        with torch.no_grad():
            output = self.encoder(torch.randn(1, 3, 224, 224))
        self.assertEqual(tuple(output.shape), (1, 2048))

    def test_eval_transform_uses_official_imagenet_v2_preset(self):
        transform_repr = repr(create_resnet50_eval_transform())
        self.assertIn("ImageClassification", transform_repr)
        self.assertIn("resize_size=[232]", transform_repr)
        self.assertIn("crop_size=[224]", transform_repr)

    def test_image_loader_bounds_source_size_before_rgb_conversion(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "large.jpg"
            Image.new("RGB", (1600, 1200), color=(120, 20, 20)).save(image_path)

            image = load_resnet50_image(image_path, max_source_side=512)

            self.assertEqual(image.mode, "RGB")
            self.assertLessEqual(max(image.size), 512)

    def test_image_loader_rejects_non_positive_source_side(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            ResNet50ImageLoader(max_source_side=0)

    def test_muon_partition_is_complete_and_disjoint(self):
        muon, fallback = split_resnet50_muon_params(self.encoder)
        muon_ids = {id(parameter) for parameter in muon}
        fallback_ids = {id(parameter) for parameter in fallback}
        all_ids = {id(parameter) for parameter in self.encoder.parameters()}

        self.assertFalse(muon_ids & fallback_ids)
        self.assertEqual(muon_ids | fallback_ids, all_ids)

    def test_muon_partition_excludes_batch_norm_and_bias_terms(self):
        muon, fallback = split_resnet50_muon_params(self.encoder)
        muon_ids = {id(parameter) for parameter in muon}
        fallback_ids = {id(parameter) for parameter in fallback}
        fallback_names = {
            name
            for name, parameter in self.encoder.named_parameters()
            if id(parameter) in fallback_ids
        }
        muon_names = {
            name
            for name, parameter in self.encoder.named_parameters()
            if id(parameter) in muon_ids
        }

        self.assertIn("backbone.bn1.weight", fallback_names)
        self.assertIn("backbone.bn1.bias", fallback_names)
        self.assertIn("backbone.conv1.weight", muon_names)
        self.assertIn("backbone.layer1.0.conv1.weight", muon_names)
        self.assertTrue(
            all(
                parameter.ndim >= 2
                for _, parameter in self.encoder.named_parameters()
                if id(parameter) in muon_ids
            )
        )


if __name__ == "__main__":
    unittest.main()
