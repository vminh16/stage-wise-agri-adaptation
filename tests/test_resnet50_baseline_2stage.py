import unittest
from types import SimpleNamespace

import torch

from experiments.resnet50_baseline_2stage import (
    build_stage1_param_groups,
    required_metric_keys,
    select_balanced_subset,
    validate_args,
)
from experiments.run_multi_seeds import METRIC_SCHEMAS
from utils.resnet50 import create_resnet50_encoder


class SampleDataset:
    def __init__(self, counts):
        self.samples = []
        for class_id, count in enumerate(counts):
            self.samples.extend(
                {"label": class_id, "path": f"{class_id}/{index}.jpg"}
                for index in range(count)
            )


class TestResNet50BaselineHarness(unittest.TestCase):
    def test_required_metric_keys_match_resnet50_runner_schema(self):
        self.assertEqual(
            set(required_metric_keys()),
            set(METRIC_SCHEMAS["resnet50"]),
        )

    def test_balanced_subset_has_exact_requested_count_and_is_reproducible(self):
        dataset = SampleDataset([20, 20, 20])
        first = select_balanced_subset(dataset, shots=16, seed=42)
        second = select_balanced_subset(dataset, shots=16, seed=42)

        self.assertEqual(len(first), 48)
        self.assertEqual(first.indices, second.indices)

    def test_adamw_stage1_groups_cover_encoder_and_head_once(self):
        encoder = create_resnet50_encoder(pretrained=False)
        head = torch.nn.Linear(encoder.num_features, 24, bias=False)
        groups = build_stage1_param_groups(
            encoder=encoder,
            head=head,
            optim_type="AdamW",
            lr_backbone=1e-5,
            lr_classifier=1e-3,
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
        }
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(set(grouped_ids), expected_ids)

    def test_muon_stage1_groups_keep_head_on_adamw_fallback(self):
        encoder = create_resnet50_encoder(pretrained=False)
        head = torch.nn.Linear(encoder.num_features, 24, bias=False)
        groups = build_stage1_param_groups(
            encoder=encoder,
            head=head,
            optim_type="Muon",
            lr_backbone=1e-5,
            lr_classifier=1e-3,
        )

        self.assertEqual(len(groups), 3)
        self.assertTrue(groups[0]["is_backbone"])
        self.assertFalse(groups[1]["is_backbone"])
        self.assertFalse(groups[2]["is_backbone"])
        self.assertEqual(
            {id(parameter) for parameter in groups[2]["params"]},
            {id(parameter) for parameter in head.parameters()},
        )
        grouped_ids = [
            id(parameter)
            for group in groups
            for parameter in group["params"]
        ]
        expected_ids = {
            id(parameter)
            for parameter in list(encoder.parameters()) + list(head.parameters())
        }
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(set(grouped_ids), expected_ids)

    def test_stage1_groups_reject_unknown_optimizer(self):
        encoder = create_resnet50_encoder(pretrained=False)
        head = torch.nn.Linear(encoder.num_features, 24, bias=False)
        with self.assertRaisesRegex(ValueError, "Unsupported optimizer"):
            build_stage1_param_groups(
                encoder=encoder,
                head=head,
                optim_type="SGD",
                lr_backbone=1e-5,
                lr_classifier=1e-3,
            )

    def test_validate_args_rejects_invalid_training_hyperparameters(self):
        defaults = {
            "epochs": 1,
            "stage2_epochs": 1,
            "bsz": 16,
            "eval_bsz": 16,
            "num_workers": 0,
            "lr_backbone": 1e-5,
            "lr_classifier": 1e-3,
            "stage2_lr": 1e-3,
            "wd": 1e-2,
            "shots": 16,
            "mix_prob": 0.5,
            "cutmix_beta": 1.0,
            "max_source_side": 2048,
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
            ("max_source_side", 0, "max-source-side"),
        ]

        for field, value, message in invalid_cases:
            with self.subTest(field=field):
                args = SimpleNamespace(**{**defaults, field: value})
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(args)


if __name__ == "__main__":
    unittest.main()
