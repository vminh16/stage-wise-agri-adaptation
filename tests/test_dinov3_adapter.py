import unittest

import torch

from utils.dinov3 import (
    DINO_MODEL_NAME,
    create_dinov3_encoder,
    create_dinov3_eval_transform,
    split_dinov3_muon_params,
)


class TestDinov3Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = create_dinov3_encoder(pretrained=False)

    def test_model_name_is_locked(self):
        self.assertEqual(
            DINO_MODEL_NAME,
            "vit_small_patch16_dinov3.lvd1689m",
        )

    def test_encoder_returns_384_dimensional_embedding(self):
        self.encoder.eval()
        with torch.no_grad():
            output = self.encoder(torch.randn(1, 3, 256, 256))
        self.assertEqual(tuple(output.shape), (1, 384))

    def test_eval_transform_is_model_native(self):
        transform = create_dinov3_eval_transform(self.encoder)
        self.assertIn("CenterCrop(size=(256, 256))", repr(transform))

    def test_muon_partition_is_complete_and_disjoint(self):
        muon, fallback = split_dinov3_muon_params(self.encoder)
        muon_ids = {id(parameter) for parameter in muon}
        fallback_ids = {id(parameter) for parameter in fallback}
        all_ids = {id(parameter) for parameter in self.encoder.parameters()}

        self.assertFalse(muon_ids & fallback_ids)
        self.assertEqual(muon_ids | fallback_ids, all_ids)

    def test_muon_partition_excludes_tokens_and_patch_embedding(self):
        muon, _ = split_dinov3_muon_params(self.encoder)
        muon_ids = {id(parameter) for parameter in muon}
        fallback_names = {
            name
            for name, parameter in self.encoder.named_parameters()
            if id(parameter) not in muon_ids
        }

        self.assertIn("cls_token", fallback_names)
        self.assertIn("reg_token", fallback_names)
        self.assertIn("patch_embed.proj.weight", fallback_names)
        self.assertTrue(
            all(
                name.startswith("blocks.") and parameter.ndim >= 2
                for name, parameter in self.encoder.named_parameters()
                if id(parameter) in muon_ids
            )
        )


if __name__ == "__main__":
    unittest.main()
