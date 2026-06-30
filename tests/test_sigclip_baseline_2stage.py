import unittest
from types import SimpleNamespace

import torch

from experiments.run_multi_seeds import METRIC_SCHEMAS
from experiments.sigclip_baseline_2stage import (
    build_stage1_param_groups,
    required_metric_keys,
    validate_args,
)
from tests.test_sigclip_adapter import TinySigclipModel
from utils.sigclip import SigclipEncoderAdapter, lock_sigclip_text_tower


class TestSigclipBaselineHarness(unittest.TestCase):
    def test_required_metric_keys_match_multi_seed_schema(self):
        self.assertEqual(
            set(required_metric_keys()),
            set(METRIC_SCHEMAS["sigclip"]),
        )

    def test_adamw_stage1_groups_cover_trainable_encoder_and_head_once(self):
        encoder = SigclipEncoderAdapter(TinySigclipModel())
        lock_sigclip_text_tower(encoder)
        head = torch.nn.Linear(encoder.num_features, 3, bias=False)

        groups = build_stage1_param_groups(
            encoder=encoder,
            head=head,
            optim_type="AdamW",
            lr_backbone=1e-6,
            lr_classifier=1e-4,
        )

        self.assertEqual(len(groups), 2)
        self.assertFalse(groups[0]["is_backbone"])
        self.assertFalse(groups[1]["is_backbone"])
        grouped_ids = [
            id(parameter)
            for group in groups
            for parameter in group["params"]
        ]
        expected_ids = {
            id(parameter)
            for parameter in list(encoder.parameters()) + list(head.parameters())
            if parameter.requires_grad
        }
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(set(grouped_ids), expected_ids)

    def test_muon_stage1_groups_keep_head_on_adamw_fallback(self):
        encoder = SigclipEncoderAdapter(TinySigclipModel())
        lock_sigclip_text_tower(encoder)
        head = torch.nn.Linear(encoder.num_features, 3, bias=False)

        groups = build_stage1_param_groups(
            encoder=encoder,
            head=head,
            optim_type="Muon",
            lr_backbone=1e-6,
            lr_classifier=1e-4,
        )

        self.assertEqual(len(groups), 3)
        self.assertTrue(groups[0]["is_backbone"])
        self.assertFalse(groups[1]["is_backbone"])
        self.assertFalse(groups[2]["is_backbone"])
        self.assertEqual(
            {id(parameter) for parameter in groups[2]["params"]},
            {id(parameter) for parameter in head.parameters()},
        )

    def test_stage1_groups_reject_unknown_optimizer(self):
        encoder = SigclipEncoderAdapter(TinySigclipModel())
        head = torch.nn.Linear(encoder.num_features, 3, bias=False)

        with self.assertRaisesRegex(ValueError, "Unsupported optimizer"):
            build_stage1_param_groups(
                encoder=encoder,
                head=head,
                optim_type="SGD",
                lr_backbone=1e-6,
                lr_classifier=1e-4,
            )

    def test_validate_args_rejects_invalid_hyperparameters(self):
        defaults = {
            "epochs": 1,
            "stage2_epochs": 1,
            "bsz": 4,
            "eval_bsz": 4,
            "num_workers": 0,
            "lr_backbone": 1e-6,
            "lr_classifier": 1e-4,
            "stage2_lr": 1e-3,
            "wd": 1e-2,
            "shots": 1,
            "mix_prob": 0.5,
            "cutmix_beta": 1.0,
            "alpha": 0.5,
            "tau": 0.6,
            "top_k": 3,
            "device": "cpu",
        }
        invalid_cases = [
            ("epochs", 0, "epochs"),
            ("stage2_epochs", 0, "stage2-epochs"),
            ("bsz", 0, "Batch sizes"),
            ("eval_bsz", 0, "Batch sizes"),
            ("num_workers", -1, "num-workers"),
            ("lr_backbone", 0.0, "Learning rates"),
            ("lr_classifier", -1.0, "Learning rates"),
            ("stage2_lr", 0.0, "Learning rates"),
            ("wd", -1.0, "weight decay"),
            ("shots", 0, "shots"),
            ("mix_prob", 1.1, "mix-prob"),
            ("cutmix_beta", -0.1, "cutmix-beta"),
            ("alpha", 1.1, "alpha"),
            ("tau", -0.1, "tau"),
            ("top_k", 0, "top-k"),
        ]

        for field, value, message in invalid_cases:
            with self.subTest(field=field):
                args = SimpleNamespace(**{**defaults, field: value})
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(args)


if __name__ == "__main__":
    unittest.main()
