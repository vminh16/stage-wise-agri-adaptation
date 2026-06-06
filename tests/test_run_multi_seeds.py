import unittest
import tempfile
import json
from pathlib import Path

from experiments.run_multi_seeds import (
    METRIC_SCHEMAS,
    aggregate_seed_results,
    build_experiment_manifest,
    calculate_mean_std,
    make_console_safe,
    prepare_output_dir,
)

class TestRunMultiSeeds(unittest.TestCase):
    def test_calculate_mean_std(self):
        # Test basic mean and sample standard deviation calculations
        values = [10.0, 20.0, 30.0]
        mean, std = calculate_mean_std(values)
        self.assertAlmostEqual(mean, 20.0)
        # Sample standard deviation (ddof=1) of [10, 20, 30] is 10.0
        self.assertAlmostEqual(std, 10.0)

        # Single element check
        mean_single, std_single = calculate_mean_std([42.0])
        self.assertEqual(mean_single, 42.0)
        self.assertEqual(std_single, 0.0)

    def test_make_console_safe_escapes_non_ascii_output(self):
        self.assertEqual(
            make_console_safe("ok █ �\n"),
            "ok \\u2588 \\ufffd\n",
        )

    def test_aggregate_seed_results(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            seeds = [42, 43]
            
            # Create mock seed directories and metrics.json files
            for seed in seeds:
                seed_dir = tmp_root / f"seed_{seed}"
                seed_dir.mkdir()
                
                mock_metrics = {
                    "overall_accuracy": 60.0 if seed == 42 else 70.0,
                    "balanced_accuracy": 40.0 if seed == 42 else 50.0,
                    "macro_f1": 30.0 if seed == 42 else 40.0,
                    "zero_shot_accuracy": 35.0,
                    "zero_shot_balanced_accuracy": 25.0,
                    "zero_shot_macro_f1": 15.0,
                    "stage1_accuracy": 55.0,
                    "stage1_balanced_accuracy": 35.0,
                    "stage1_macro_f1": 25.0
                }
                
                with open(seed_dir / "metrics.json", "w") as f:
                    json.dump(mock_metrics, f)
            
            # Run the aggregation
            summary = aggregate_seed_results(tmp_root, seeds)
            
            # Verify aggregated stats (Mean of 60 and 70 is 65.0)
            self.assertAlmostEqual(summary["overall_accuracy"]["mean"], 65.0)
            self.assertAlmostEqual(summary["balanced_accuracy"]["mean"], 45.0)
            self.assertAlmostEqual(summary["macro_f1"]["mean"], 35.0)
            
            # Verify the output summary file was written correctly
            summary_file = tmp_root / "summary_2_seeds.json"
            self.assertTrue(summary_file.exists())
            
            with open(summary_file, "r") as f:
                saved_summary = json.load(f)
            self.assertAlmostEqual(saved_summary["overall_accuracy"]["mean"], 65.0)
            self.assertEqual(saved_summary["_metadata"]["requested_seeds"], seeds)
            self.assertEqual(saved_summary["_metadata"]["completed_seeds"], seeds)

    def test_aggregate_seed_results_fails_if_a_seed_metric_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            (tmp_root / "seed_42").mkdir()

            with self.assertRaisesRegex(FileNotFoundError, "seed 42"):
                aggregate_seed_results(tmp_root, [42])

    def test_aggregate_seed_results_supports_dinov3_schema(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            seed_dir = tmp_root / "seed_42"
            seed_dir.mkdir()
            metrics = {
                "overall_accuracy": 70.0,
                "balanced_accuracy": 60.0,
                "macro_f1": 55.0,
                "linear_probe_accuracy": 50.0,
                "linear_probe_balanced_accuracy": 40.0,
                "linear_probe_macro_f1": 35.0,
                "stage1_accuracy": 65.0,
                "stage1_balanced_accuracy": 52.0,
                "stage1_macro_f1": 48.0,
            }
            (seed_dir / "metrics.json").write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )

            summary = aggregate_seed_results(
                tmp_root,
                [42],
                metric_schema="dinov3",
            )

            self.assertEqual(
                METRIC_SCHEMAS["dinov3"][3],
                "linear_probe_accuracy",
            )
            self.assertEqual(
                summary["linear_probe_accuracy"]["mean"],
                50.0,
            )

    def test_aggregate_seed_results_supports_clip_rq2_schema(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            seed_dir = tmp_root / "seed_42"
            seed_dir.mkdir()
            metrics = {
                "overall_accuracy": 68.0,
                "balanced_accuracy": 58.0,
                "macro_f1": 53.0,
                "zero_shot_accuracy": 42.0,
                "zero_shot_balanced_accuracy": 28.0,
                "zero_shot_macro_f1": 22.0,
                "stage1_raw_accuracy": 63.0,
                "stage1_raw_balanced_accuracy": 38.0,
                "stage1_raw_macro_f1": 35.0,
                "stage1_postprocess_accuracy": 64.0,
                "stage1_postprocess_balanced_accuracy": 40.0,
                "stage1_postprocess_macro_f1": 37.0,
                "stage1_accuracy": 64.0,
                "stage1_balanced_accuracy": 40.0,
                "stage1_macro_f1": 37.0,
            }
            (seed_dir / "metrics.json").write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )

            summary = aggregate_seed_results(
                tmp_root,
                [42],
                metric_schema="clip_rq2",
            )

            self.assertIn("stage1_raw_accuracy", METRIC_SCHEMAS["clip_rq2"])
            self.assertEqual(summary["stage1_raw_accuracy"]["mean"], 63.0)

    def test_aggregate_seed_results_supports_resnet50_schema(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            seed_dir = tmp_root / "seed_42"
            seed_dir.mkdir()
            metrics = {
                "overall_accuracy": 68.0,
                "balanced_accuracy": 58.0,
                "macro_f1": 53.0,
                "linear_probe_accuracy": 48.0,
                "linear_probe_balanced_accuracy": 38.0,
                "linear_probe_macro_f1": 33.0,
                "stage1_accuracy": 63.0,
                "stage1_balanced_accuracy": 50.0,
                "stage1_macro_f1": 46.0,
            }
            (seed_dir / "metrics.json").write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )

            summary = aggregate_seed_results(
                tmp_root,
                [42],
                metric_schema="resnet50",
            )

            self.assertEqual(
                METRIC_SCHEMAS["resnet50"][3],
                "linear_probe_accuracy",
            )
            self.assertEqual(
                summary["linear_probe_accuracy"]["mean"],
                48.0,
            )

    def test_prepare_output_dir_refuses_to_overwrite_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "existing"
            output_dir.mkdir()
            (output_dir / "metrics.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "already contains artifacts"):
                prepare_output_dir(output_dir, resume=False)

            prepare_output_dir(output_dir, resume=True)

    def test_build_experiment_manifest_snapshots_split_provenance(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            split_metadata_path = tmp_root / "split_metadata.json"
            split_metadata_path.write_text(
                json.dumps({"manifest_sha256": "manifest-hash", "seed": 42}),
                encoding="utf-8",
            )
            split_paths = {}
            for split_name in ["train", "val", "test"]:
                split_path = tmp_root / f"{split_name}.csv"
                split_path.write_text(f"{split_name}\n", encoding="utf-8")
                split_paths[split_name] = split_path

            manifest = build_experiment_manifest(
                script="experiments/clip_baseline_2stage.py",
                seeds=[42, 43],
                extra_args=["--optim", "AdamW"],
                checkpoint_policy="none",
                split_metadata_path=split_metadata_path,
                split_paths=split_paths,
            )

            self.assertEqual(manifest["seeds"], [42, 43])
            self.assertEqual(manifest["checkpoint_policy"], "none")
            self.assertEqual(manifest["metric_schema"], "clip")
            self.assertEqual(manifest["split_provenance"]["metadata"]["manifest_sha256"], "manifest-hash")
            self.assertEqual(
                sorted(manifest["split_provenance"]["split_files_sha256"]),
                ["test", "train", "val"],
            )

if __name__ == "__main__":
    unittest.main()
