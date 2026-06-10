import unittest

from experiments.rq3_prediction_analysis import (
    build_calibration_bins,
    extract_failure_cases,
    select_ranked_error_cases,
    select_prediction_examples,
    summarize_predictions,
)


class TestRQ3PredictionAnalysis(unittest.TestCase):
    def test_summarize_predictions_reports_topk_and_calibration(self):
        rows = [
            {
                "path": "a.jpg",
                "target_label": "class_a",
                "top1_label": "class_a",
                "top1_confidence": "0.90",
                "top1_correct": "True",
                "top2_label": "class_b",
                "top3_label": "class_c",
            },
            {
                "path": "b.jpg",
                "target_label": "class_b",
                "top1_label": "class_c",
                "top1_confidence": "0.80",
                "top1_correct": "False",
                "top2_label": "class_b",
                "top3_label": "class_a",
            },
            {
                "path": "c.jpg",
                "target_label": "class_c",
                "top1_label": "class_b",
                "top1_confidence": "0.20",
                "top1_correct": "False",
                "top2_label": "class_a",
                "top3_label": "class_c",
            },
        ]

        summary = summarize_predictions(rows, num_bins=2)

        self.assertEqual(summary["row_count"], 3)
        self.assertAlmostEqual(summary["top1_accuracy"], 1 / 3)
        self.assertAlmostEqual(summary["top3_accuracy"], 1.0)
        self.assertAlmostEqual(summary["mean_top1_confidence"], (0.9 + 0.8 + 0.2) / 3)
        self.assertEqual(summary["top1_error_count"], 2)
        self.assertEqual(summary["top3_rescue_count"], 2)
        self.assertEqual(summary["confidence_source"], "raw_softmax_over_stage2_classifier_logits")
        self.assertGreater(summary["ece"], 0.0)

    def test_build_calibration_bins_handles_confidence_one_in_last_bin(self):
        rows = [
            {"top1_confidence": "1.0", "top1_correct": "True"},
            {"top1_confidence": "0.0", "top1_correct": "False"},
        ]

        bins = build_calibration_bins(rows, num_bins=10)

        self.assertEqual(bins[0]["count"], 1)
        self.assertEqual(bins[-1]["count"], 1)
        self.assertAlmostEqual(bins[-1]["accuracy"], 1.0)
        self.assertAlmostEqual(bins[-1]["mean_confidence"], 1.0)

    def test_extract_failure_cases_marks_high_confidence_errors_and_low_confidence_correct(self):
        rows = [
            {"path": "wrong.jpg", "top1_confidence": "0.95", "top1_correct": "False"},
            {"path": "uncertain.jpg", "top1_confidence": "0.30", "top1_correct": "True"},
            {"path": "normal.jpg", "top1_confidence": "0.60", "top1_correct": "True"},
        ]

        failures = extract_failure_cases(rows, high_confidence_threshold=0.8, low_confidence_threshold=0.4)

        self.assertEqual([row["path"] for row in failures], ["wrong.jpg", "uncertain.jpg"])
        self.assertEqual(failures[0]["case_type"], "high_confidence_error")
        self.assertEqual(failures[1]["case_type"], "low_confidence_correct")

    def test_select_prediction_examples_returns_balanced_case_types(self):
        rows = [
            {"path": "correct.jpg", "target_label": "a", "top1_label": "a", "top1_confidence": "0.99", "top1_correct": "True"},
            {"path": "error.jpg", "target_label": "b", "top1_label": "c", "top1_confidence": "0.98", "top1_correct": "False"},
            {"path": "rescue.jpg", "target_label": "b", "top1_label": "c", "top2_label": "b", "top1_confidence": "0.70", "top1_correct": "False"},
            {"path": "uncertain.jpg", "target_label": "d", "top1_label": "d", "top1_confidence": "0.20", "top1_correct": "True"},
        ]

        examples = select_prediction_examples(rows, limit_per_type=1)
        case_types = {row["case_type"] for row in examples}

        self.assertIn("high_confidence_correct", case_types)
        self.assertIn("high_confidence_error", case_types)
        self.assertIn("top3_rescue", case_types)
        self.assertIn("low_confidence_correct", case_types)

    def test_select_ranked_error_cases_is_threshold_free(self):
        rows = [
            {"path": "low.jpg", "target_label": "a", "top1_label": "b", "top1_confidence": "0.10", "top1_correct": "False"},
            {"path": "high.jpg", "target_label": "a", "top1_label": "c", "top1_confidence": "0.40", "top1_correct": "False"},
            {"path": "correct.jpg", "target_label": "a", "top1_label": "a", "top1_confidence": "0.99", "top1_correct": "True"},
        ]

        ranked = select_ranked_error_cases(rows, limit=1)

        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["path"], "high.jpg")
        self.assertEqual(ranked[0]["case_type"], "top_confidence_error")


if __name__ == "__main__":
    unittest.main()
