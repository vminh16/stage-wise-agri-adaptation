import unittest
import tempfile
import json
from pathlib import Path

from experiments.run_multi_seeds import calculate_mean_std, aggregate_seed_results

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
            summary_file = tmp_root / "summary_5_seeds.json"
            self.assertTrue(summary_file.exists())
            
            with open(summary_file, "r") as f:
                saved_summary = json.load(f)
            self.assertAlmostEqual(saved_summary["overall_accuracy"]["mean"], 65.0)

if __name__ == "__main__":
    unittest.main()
