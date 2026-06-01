import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.clip_baseline_2stage import (
    build_split_provenance,
    create_data_loader_generator,
    ensure_output_dir,
    seed_worker,
    should_save_checkpoint,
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
