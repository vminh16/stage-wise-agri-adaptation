import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

plt.switch_backend("agg")


def to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value):
    return float(value)


def top_labels(row, max_k=3):
    labels = []
    for rank in range(1, max_k + 1):
        key = f"top{rank}_label"
        if key in row and row[key] != "":
            labels.append(row[key])
    return labels


def read_prediction_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_calibration_bins(rows, num_bins=10):
    if num_bins <= 0:
        raise ValueError("--num-bins must be positive")

    bins = [
        {
            "bin_id": idx,
            "lower": idx / num_bins,
            "upper": (idx + 1) / num_bins,
            "count": 0,
            "accuracy": 0.0,
            "mean_confidence": 0.0,
            "gap": 0.0,
        }
        for idx in range(num_bins)
    ]
    correct_counts = [0 for _ in range(num_bins)]
    confidence_sums = [0.0 for _ in range(num_bins)]

    for row in rows:
        confidence = to_float(row["top1_confidence"])
        bin_id = min(int(confidence * num_bins), num_bins - 1)
        bin_id = max(bin_id, 0)
        bins[bin_id]["count"] += 1
        correct_counts[bin_id] += int(to_bool(row["top1_correct"]))
        confidence_sums[bin_id] += confidence

    for idx, bucket in enumerate(bins):
        count = bucket["count"]
        if count > 0:
            bucket["accuracy"] = correct_counts[idx] / count
            bucket["mean_confidence"] = confidence_sums[idx] / count
            bucket["gap"] = abs(bucket["accuracy"] - bucket["mean_confidence"])

    return bins


def expected_calibration_error(calibration_bins, total_count):
    if total_count <= 0:
        return 0.0
    return sum((bucket["count"] / total_count) * bucket["gap"] for bucket in calibration_bins)


def is_topk_correct(row, max_k=3):
    return row["target_label"] in top_labels(row, max_k=max_k)


def summarize_predictions(rows, num_bins=10):
    if not rows:
        raise ValueError("No prediction rows found")

    total = len(rows)
    top1_correct_count = sum(int(to_bool(row["top1_correct"])) for row in rows)
    top3_correct_count = sum(int(is_topk_correct(row, max_k=3)) for row in rows)
    top3_rescue_count = sum(
        int((not to_bool(row["top1_correct"])) and is_topk_correct(row, max_k=3))
        for row in rows
    )
    confidences = [to_float(row["top1_confidence"]) for row in rows]
    calibration_bins = build_calibration_bins(rows, num_bins=num_bins)

    high_confidence_error_count = sum(
        int((not to_bool(row["top1_correct"])) and to_float(row["top1_confidence"]) >= 0.8)
        for row in rows
    )
    low_confidence_correct_count = sum(
        int(to_bool(row["top1_correct"]) and to_float(row["top1_confidence"]) <= 0.4)
        for row in rows
    )

    return {
        "row_count": total,
        "confidence_source": "raw_softmax_over_stage2_classifier_logits",
        "confidence_note": "Scores are not post-hoc calibrated; use ECE and calibration bins before threshold deployment.",
        "top1_accuracy": top1_correct_count / total,
        "top3_accuracy": top3_correct_count / total,
        "top1_error_count": total - top1_correct_count,
        "top3_rescue_count": top3_rescue_count,
        "mean_top1_confidence": sum(confidences) / total,
        "ece": expected_calibration_error(calibration_bins, total),
        "high_confidence_error_count": high_confidence_error_count,
        "low_confidence_correct_count": low_confidence_correct_count,
    }


def extract_failure_cases(rows, high_confidence_threshold=0.8, low_confidence_threshold=0.4):
    selected = []
    for row in rows:
        confidence = to_float(row["top1_confidence"])
        is_correct = to_bool(row["top1_correct"])
        case_type = None
        if not is_correct and confidence >= high_confidence_threshold:
            case_type = "high_confidence_error"
        elif is_correct and confidence <= low_confidence_threshold:
            case_type = "low_confidence_correct"

        if case_type:
            copied = dict(row)
            copied["case_type"] = case_type
            selected.append(copied)

    selected.sort(key=lambda row: (row["case_type"], -to_float(row["top1_confidence"])))
    return selected


def count_confusion_pairs(rows):
    counter = Counter()
    for row in rows:
        if not to_bool(row["top1_correct"]):
            counter[(row["target_label"], row["top1_label"])] += 1

    return [
        {"target_label": target, "predicted_label": predicted, "count": count}
        for (target, predicted), count in sorted(counter.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]


def count_group_errors(rows, group_key):
    groups = defaultdict(lambda: {"total": 0, "correct": 0})
    for row in rows:
        group = row.get(group_key, "") or "unknown"
        groups[group]["total"] += 1
        groups[group]["correct"] += int(to_bool(row["top1_correct"]))

    output = []
    for group, values in sorted(groups.items(), key=lambda item: item[0]):
        total = values["total"]
        correct = values["correct"]
        output.append(
            {
                group_key: group,
                "total": total,
                "correct": correct,
                "errors": total - correct,
                "accuracy": correct / total if total else 0.0,
                "error_rate": (total - correct) / total if total else 0.0,
            }
        )
    return output


def select_ranked_error_cases(rows, limit=30):
    error_rows = [row for row in rows if not to_bool(row["top1_correct"])]
    selected = sorted(error_rows, key=lambda row: -to_float(row["top1_confidence"]))[:limit]
    output = []
    for row in selected:
        copied = dict(row)
        copied["case_type"] = "top_confidence_error"
        copied["top3_rescue"] = is_topk_correct(row, max_k=3)
        output.append(copied)
    return output


def select_prediction_examples(rows, limit_per_type=3):
    cases = []

    def add_case(case_type, candidates):
        for row in candidates[:limit_per_type]:
            copied = dict(row)
            copied["case_type"] = case_type
            cases.append(copied)

    correct_rows = [row for row in rows if to_bool(row["top1_correct"])]
    error_rows = [row for row in rows if not to_bool(row["top1_correct"])]
    rescue_rows = [row for row in error_rows if is_topk_correct(row, max_k=3)]

    add_case("high_confidence_correct", sorted(correct_rows, key=lambda row: -to_float(row["top1_confidence"])))
    add_case("high_confidence_error", sorted(error_rows, key=lambda row: -to_float(row["top1_confidence"])))
    add_case("top3_rescue", sorted(rescue_rows, key=lambda row: -to_float(row["top1_confidence"])))
    add_case("low_confidence_correct", sorted(correct_rows, key=lambda row: to_float(row["top1_confidence"])))

    return cases


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = sorted({field for row in rows for field in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4, ensure_ascii=False)


def plot_calibration_curve(calibration_bins, output_path):
    x_values = [bucket["mean_confidence"] for bucket in calibration_bins if bucket["count"] > 0]
    y_values = [bucket["accuracy"] for bucket in calibration_bins if bucket["count"] > 0]
    sizes = [max(bucket["count"], 1) * 12 for bucket in calibration_bins if bucket["count"] > 0]

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    if x_values:
        plt.scatter(x_values, y_values, s=sizes, color="#1f77b4", alpha=0.75, label="Observed bins")
        plt.plot(x_values, y_values, color="#1f77b4", alpha=0.75)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Mean top-1 confidence")
    plt.ylabel("Top-1 accuracy")
    plt.title("RQ3 Calibration Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_confidence_histogram(rows, output_path):
    correct = [to_float(row["top1_confidence"]) for row in rows if to_bool(row["top1_correct"])]
    errors = [to_float(row["top1_confidence"]) for row in rows if not to_bool(row["top1_correct"])]

    plt.figure(figsize=(8, 5))
    bins = [idx / 10 for idx in range(11)]
    plt.hist(correct, bins=bins, alpha=0.70, label="Correct", color="#2ca02c")
    plt.hist(errors, bins=bins, alpha=0.70, label="Error", color="#d62728")
    plt.xlabel("Top-1 confidence")
    plt.ylabel("Image count")
    plt.title("RQ3 Confidence Distribution")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def load_metrics_json(path):
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_paper_table_row(run_name, summary, metrics):
    return {
        "run_name": run_name,
        "top1_accuracy_percent": summary["top1_accuracy"] * 100,
        "top3_accuracy_percent": summary["top3_accuracy"] * 100,
        "balanced_accuracy_percent": metrics.get("balanced_accuracy", ""),
        "macro_f1_percent": metrics.get("macro_f1", ""),
        "ece_percent": summary["ece"] * 100,
        "mean_top1_confidence_percent": summary["mean_top1_confidence"] * 100,
        "latency_ms_per_image": metrics.get("inference_latency_ms", ""),
        "peak_vram_mb": metrics.get("inference_peak_vram_mb", ""),
        "top1_error_count": summary["top1_error_count"],
        "top3_rescue_count": summary["top3_rescue_count"],
        "high_confidence_error_count": summary["high_confidence_error_count"],
    }


PAPER_TABLE_FIELDS = [
    "run_name",
    "top1_accuracy_percent",
    "top3_accuracy_percent",
    "balanced_accuracy_percent",
    "macro_f1_percent",
    "ece_percent",
    "mean_top1_confidence_percent",
    "latency_ms_per_image",
    "peak_vram_mb",
    "top1_error_count",
    "top3_rescue_count",
    "high_confidence_error_count",
]


def main():
    parser = argparse.ArgumentParser(description="RQ3 practical prediction artifact analysis")
    parser.add_argument("--predictions-csv", required=True, help="Path to predictions_test.csv")
    parser.add_argument("--output-dir", required=True, help="Directory to save RQ3 analysis artifacts")
    parser.add_argument("--metrics-json", default=None, help="Optional metrics.json from the same seed run")
    parser.add_argument("--run-name", default="rq3_clip_muon_seed42", help="Run label used in paper_table_rq3.csv")
    parser.add_argument("--num-bins", type=int, default=10, help="Number of calibration bins")
    parser.add_argument("--high-confidence-threshold", type=float, default=0.8, help="Threshold for high-confidence error mining")
    parser.add_argument("--low-confidence-threshold", type=float, default=0.4, help="Threshold for low-confidence correct mining")
    args = parser.parse_args()

    predictions_path = Path(args.predictions_csv)
    if not predictions_path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {predictions_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_prediction_rows(predictions_path)
    summary = summarize_predictions(rows, num_bins=args.num_bins)
    metrics = load_metrics_json(args.metrics_json)
    if metrics:
        summary["training_metrics"] = {
            "overall_accuracy": metrics.get("overall_accuracy"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "inference_latency_ms": metrics.get("inference_latency_ms"),
            "inference_peak_vram_mb": metrics.get("inference_peak_vram_mb"),
        }

    calibration_bins = build_calibration_bins(rows, num_bins=args.num_bins)
    failure_cases = extract_failure_cases(
        rows,
        high_confidence_threshold=args.high_confidence_threshold,
        low_confidence_threshold=args.low_confidence_threshold,
    )
    examples = select_prediction_examples(rows, limit_per_type=3)

    write_json(output_dir / "prediction_summary.json", summary)
    write_csv(
        output_dir / "calibration_bins.csv",
        calibration_bins,
        fieldnames=["bin_id", "lower", "upper", "count", "accuracy", "mean_confidence", "gap"],
    )
    write_csv(output_dir / "failure_cases.csv", failure_cases, fieldnames=["case_type", *rows[0].keys()])
    write_csv(
        output_dir / "ranked_error_cases.csv",
        select_ranked_error_cases(rows, limit=30),
        fieldnames=["case_type", "top3_rescue", *rows[0].keys()],
    )
    write_csv(
        output_dir / "confusion_pairs.csv",
        count_confusion_pairs(rows),
        fieldnames=["target_label", "predicted_label", "count"],
    )
    write_csv(
        output_dir / "error_by_product.csv",
        count_group_errors(rows, "product"),
        fieldnames=["product", "total", "correct", "errors", "accuracy", "error_rate"],
    )
    write_csv(
        output_dir / "error_by_origin.csv",
        count_group_errors(rows, "origin"),
        fieldnames=["origin", "total", "correct", "errors", "accuracy", "error_rate"],
    )
    write_csv(
        output_dir / "error_by_extension.csv",
        count_group_errors(rows, "extension"),
        fieldnames=["extension", "total", "correct", "errors", "accuracy", "error_rate"],
    )
    write_csv(output_dir / "prediction_examples.csv", examples, fieldnames=["case_type", *rows[0].keys()])
    write_csv(
        output_dir / "paper_table_rq3.csv",
        [build_paper_table_row(args.run_name, summary, metrics)],
        fieldnames=PAPER_TABLE_FIELDS,
    )

    plot_calibration_curve(calibration_bins, output_dir / "calibration_curve.png")
    plot_confidence_histogram(rows, output_dir / "confidence_histogram.png")

    print(f"RQ3 artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
