import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from experiments.clip_baseline_2stage import (
    build_prediction_row,
    build_split_provenance,
    create_data_loader_generator,
    ensure_output_dir,
    seed_worker,
    should_save_checkpoint,
    summarize_evaluation,
    validate_args,
)


class TestClipBaselineHarness(unittest.TestCase):
    def test_checkpoint_policy(self):
        self.assertFalse(should_save_checkpoint("none", "stage1"))
        self.assertFalse(should_save_checkpoint("none", "stage2"))
        self.assertFalse(should_save_checkpoint("stage2", "stage1"))
        self.assertTrue(should_save_checkpoint("stage2", "stage2"))
        self.assertTrue(should_save_checkpoint("both", "stage1"))
        self.assertTrue(should_save_checkpoint("both", "stage2"))

        with self.assertRaisesRegex(ValueError, "Unknown checkpoint policy"):
            should_save_checkpoint("invalid", "stage1")

    def test_ensure_output_dir_refuses_to_overwrite_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "seed_42"
            output_dir.mkdir()
            (output_dir / "metrics.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "already contains artifacts"):
                ensure_output_dir(output_dir, allow_existing=False)

            ensure_output_dir(output_dir, allow_existing=True)

    def test_data_loader_generator_is_reproducible(self):
        first = create_data_loader_generator(42)
        second = create_data_loader_generator(42)
        third = create_data_loader_generator(43)

        first_order = torch.randperm(20, generator=first)
        second_order = torch.randperm(20, generator=second)
        third_order = torch.randperm(20, generator=third)

        self.assertTrue(torch.equal(first_order, second_order))
        self.assertFalse(torch.equal(first_order, third_order))

    def test_summarize_evaluation_reports_percentage_metrics(self):
        summary = summarize_evaluation(
            75.0,
            np.array(
                [
                    [2, 0],
                    [1, 1],
                ]
            ),
        )

        self.assertEqual(summary["accuracy"], 75.0)
        self.assertAlmostEqual(summary["balanced_accuracy"], 75.0)
        self.assertAlmostEqual(summary["macro_f1"], 73.33333333333333)

    def test_build_prediction_row_exports_topk_metadata(self):
        sample = {
            "path": Path("data/tlu-states/class_a/image.jpg"),
            "origin": "field",
            "product": "tomato",
            "extension": ".jpg",
        }
        row = build_prediction_row(
            sample=sample,
            true_id=1,
            pred_ids=[1, 0, 2],
            pred_probs=[0.72, 0.20, 0.08],
            classes_list=["class_a", "class_b", "class_c"],
        )

        self.assertEqual(row["path"], "data\\tlu-states\\class_a\\image.jpg")
        self.assertEqual(row["target_id"], 1)
        self.assertEqual(row["target_label"], "class_b")
        self.assertEqual(row["top1_id"], 1)
        self.assertEqual(row["top1_label"], "class_b")
        self.assertAlmostEqual(row["top1_confidence"], 0.72)
        self.assertTrue(row["top1_correct"])
        self.assertEqual(row["top2_label"], "class_a")
        self.assertEqual(row["top3_label"], "class_c")
        self.assertEqual(row["origin"], "field")
        self.assertEqual(row["product"], "tomato")
        self.assertEqual(row["extension"], ".jpg")

    def test_validate_args_rejects_invalid_hyperparameters(self):
        class Args:
            epochs = 5
            stage2_epochs = 10
            bsz = 16
            lr_backbone = 1e-6
            lr_classifier = 1e-4
            wd = 1e-2
            shots = 16
            mix_prob = 0.5
            cutmix_beta = 1.0
            alpha = 0.5
            tau = 0.6
            top_k = 3
            device = "cpu"

        validate_args(Args)

        invalid_cases = [
            ("epochs", 0, "--epochs"),
            ("stage2_epochs", 0, "--stage2-epochs"),
            ("bsz", 0, "--bsz"),
            ("lr_backbone", 0.0, "Learning rates"),
            ("lr_classifier", 0.0, "Learning rates"),
            ("wd", -1e-2, "--wd"),
            ("shots", 0, "--shots"),
            ("mix_prob", 1.1, "--mix-prob"),
            ("cutmix_beta", -0.1, "--cutmix-beta"),
            ("alpha", 1.1, "--alpha"),
            ("tau", -0.1, "--tau"),
            ("top_k", 0, "--top-k"),
        ]
        for name, value, message in invalid_cases:
            with self.subTest(name=name):
                original = getattr(Args, name)
                setattr(Args, name, value)
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(Args)
                setattr(Args, name, original)

    @patch("experiments.clip_baseline_2stage.random.seed")
    @patch("experiments.clip_baseline_2stage.np.random.seed")
    @patch("experiments.clip_baseline_2stage.torch.initial_seed", return_value=123)
    def test_seed_worker_uses_torch_worker_seed(self, _initial_seed, numpy_seed, python_seed):
        seed_worker(worker_id=7)

        numpy_seed.assert_called_once_with(123)
        python_seed.assert_called_once_with(123)

    def test_build_split_provenance_hashes_inputs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            metadata_path = tmp_root / "split_metadata.json"
            metadata_path.write_text(
                json.dumps({"manifest_sha256": "manifest-hash"}),
                encoding="utf-8",
            )
            split_paths = []
            for split_name in ["train", "val", "test"]:
                split_path = tmp_root / f"{split_name}.csv"
                split_path.write_text(f"{split_name}\n", encoding="utf-8")
                split_paths.append(split_path)

            provenance = build_split_provenance(
                split_metadata_path=metadata_path,
                train_csv=split_paths[0],
                val_csv=split_paths[1],
                test_csv=split_paths[2],
            )

            self.assertEqual(provenance["metadata"]["manifest_sha256"], "manifest-hash")
            self.assertEqual(sorted(provenance["split_files_sha256"]), ["test", "train", "val"])


if __name__ == "__main__":
    unittest.main()
