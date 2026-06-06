import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.dinov3_baseline_2stage import (
    LINEAR_PROBE_C_GRID,
    build_split_provenance,
    build_stage1_param_groups,
    calculate_scores,
    configure_deterministic_sdp,
    ensure_output_dir,
    fit_frozen_linear_probe,
    required_metric_keys,
    read_classes,
    select_balanced_subset,
    should_save_checkpoint,
    validate_args,
)
from experiments.run_multi_seeds import METRIC_SCHEMAS
from utils.dinov3 import create_dinov3_encoder


class SampleDataset:
    def __init__(self, counts):
        self.samples = []
        for class_id, count in enumerate(counts):
            self.samples.extend(
                {"label": class_id, "path": f"{class_id}/{index}.jpg"}
                for index in range(count)
            )


class TestDinov3BaselineHarness(unittest.TestCase):
    def test_output_dir_refuses_to_overwrite_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "seed_42"
            output_dir.mkdir()
            (output_dir / "metrics.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "already contains"):
                ensure_output_dir(output_dir)

    def test_checkpoint_policy(self):
        self.assertFalse(should_save_checkpoint("none", "stage1"))
        self.assertFalse(should_save_checkpoint("stage2", "stage1"))
        self.assertTrue(should_save_checkpoint("stage2", "stage2"))
        self.assertTrue(should_save_checkpoint("both", "stage1"))
        self.assertTrue(should_save_checkpoint("both", "stage2"))
        with self.assertRaisesRegex(ValueError, "Unknown checkpoint policy"):
            should_save_checkpoint("invalid", "stage1")

    def test_balanced_subset_has_exact_requested_count_and_is_reproducible(self):
        dataset = SampleDataset([20, 20, 20])
        first = select_balanced_subset(dataset, shots=16, seed=42)
        second = select_balanced_subset(dataset, shots=16, seed=42)

        self.assertEqual(len(first), 48)
        self.assertEqual(first.indices, second.indices)

    def test_balanced_subset_rejects_non_positive_shots(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            select_balanced_subset(SampleDataset([20]), shots=0, seed=42)

    def test_balanced_subset_rejects_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            select_balanced_subset(SampleDataset([]), shots=16, seed=42)

    def test_balanced_subset_fails_when_a_class_has_too_few_images(self):
        with self.assertRaisesRegex(ValueError, "requested 16"):
            select_balanced_subset(
                SampleDataset([20, 15, 20]),
                shots=16,
                seed=42,
            )

    def test_split_provenance_hashes_metadata_and_csv_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            metadata = tmp_root / "split_metadata.json"
            metadata.write_text(
                json.dumps({"manifest_sha256": "manifest-hash"}),
                encoding="utf-8",
            )
            split_paths = {}
            for split_name in ["train", "val", "test"]:
                split_path = tmp_root / f"{split_name}.csv"
                split_path.write_text(f"{split_name}\n", encoding="utf-8")
                split_paths[split_name] = split_path

            provenance = build_split_provenance(
                metadata,
                split_paths["train"],
                split_paths["val"],
                split_paths["test"],
            )

            self.assertEqual(
                provenance["metadata"]["manifest_sha256"],
                "manifest-hash",
            )
            self.assertEqual(
                sorted(provenance["split_files_sha256"]),
                ["test", "train", "val"],
            )

    def test_muon_stage1_groups_keep_head_on_adamw_fallback(self):
        encoder = create_dinov3_encoder(pretrained=False)
        head = torch.nn.Linear(encoder.num_features, 24, bias=False)
        groups = build_stage1_param_groups(
            encoder=encoder,
            head=head,
            optim_type="Muon",
            lr_backbone=1e-5,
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
        encoder = create_dinov3_encoder(pretrained=False)
        head = torch.nn.Linear(encoder.num_features, 24, bias=False)
        with self.assertRaisesRegex(ValueError, "Unsupported optimizer"):
            build_stage1_param_groups(
                encoder=encoder,
                head=head,
                optim_type="SGD",
                lr_backbone=1e-5,
                lr_classifier=1e-4,
            )

    def test_frozen_probe_selects_regularization_from_validation(self):
        train_x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        train_y = np.array([0, 0, 1, 1])
        val_x = np.array([[-1.5], [1.5]])
        val_y = np.array([0, 1])

        model, best_c, val_metrics = fit_frozen_linear_probe(
            train_x,
            train_y,
            val_x,
            val_y,
        )

        self.assertIn(best_c, LINEAR_PROBE_C_GRID)
        self.assertEqual(model.class_weight, "balanced")
        self.assertIn("balanced_accuracy", val_metrics)
        self.assertEqual(model.predict(val_x).tolist(), val_y.tolist())

    def test_required_metric_keys_match_dinov3_runner_schema(self):
        self.assertEqual(
            set(required_metric_keys()),
            set(METRIC_SCHEMAS["dinov3"]),
        )

    def test_calculate_scores_handles_class_without_test_examples(self):
        scores = calculate_scores(
            np.array(
                [
                    [2, 0],
                    [0, 0],
                ]
            )
        )

        self.assertEqual(scores["accuracy"], 100.0)
        self.assertEqual(scores["balanced_accuracy"], 50.0)
        self.assertEqual(scores["macro_f1"], 50.0)

    def test_calculate_scores_rejects_empty_matrix(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            calculate_scores(np.zeros((2, 2), dtype=int))

    def test_read_classes_rejects_non_contiguous_ids(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "train.csv"
            csv_path.write_text(
                "class_id,label\n0,first\n2,third\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "contiguous"):
                read_classes(csv_path)

    def test_validate_args_rejects_mix_probability_outside_unit_interval(self):
        args = SimpleNamespace(
            epochs=1,
            stage2_epochs=1,
            bsz=16,
            eval_bsz=16,
            num_workers=0,
            lr_backbone=1e-5,
            lr_classifier=1e-4,
            stage2_lr=1e-3,
            wd=1e-2,
            shots=16,
            mix_prob=1.1,
            cutmix_beta=1.0,
            device="cpu",
        )

        with self.assertRaisesRegex(ValueError, "mix-prob"):
            validate_args(args)

    def test_validate_args_rejects_invalid_training_hyperparameters(self):
        defaults = {
            "epochs": 1,
            "stage2_epochs": 1,
            "bsz": 16,
            "eval_bsz": 16,
            "num_workers": 0,
            "lr_backbone": 1e-5,
            "lr_classifier": 1e-4,
            "stage2_lr": 1e-3,
            "wd": 1e-2,
            "shots": 16,
            "mix_prob": 0.5,
            "cutmix_beta": 1.0,
            "device": "cpu",
        }
        invalid_cases = [
            ("num_workers", -1, "num-workers"),
            ("lr_backbone", 0.0, "Learning rates"),
            ("lr_classifier", -1.0, "Learning rates"),
            ("stage2_lr", 0.0, "Learning rates"),
            ("wd", -1.0, "weight decay"),
            ("shots", 0, "shots"),
        ]

        for field, value, message in invalid_cases:
            with self.subTest(field=field):
                args = SimpleNamespace(**{**defaults, field: value})
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(args)

    @patch("experiments.dinov3_baseline_2stage.torch.backends.cuda.enable_math_sdp")
    @patch("experiments.dinov3_baseline_2stage.torch.backends.cuda.enable_cudnn_sdp")
    @patch("experiments.dinov3_baseline_2stage.torch.backends.cuda.enable_mem_efficient_sdp")
    @patch("experiments.dinov3_baseline_2stage.torch.backends.cuda.enable_flash_sdp")
    def test_deterministic_mode_uses_math_sdp_only(
        self,
        enable_flash,
        enable_mem_efficient,
        enable_cudnn,
        enable_math,
    ):
        configure_deterministic_sdp(enabled=True)

        enable_flash.assert_called_once_with(False)
        enable_mem_efficient.assert_called_once_with(False)
        enable_cudnn.assert_called_once_with(False)
        enable_math.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
