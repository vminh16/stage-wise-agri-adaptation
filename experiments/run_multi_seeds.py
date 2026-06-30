import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


METRIC_SCHEMAS = {
    "clip": [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "zero_shot_accuracy",
        "zero_shot_balanced_accuracy",
        "zero_shot_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ],
    "clip_rq2": [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "zero_shot_accuracy",
        "zero_shot_balanced_accuracy",
        "zero_shot_macro_f1",
        "stage1_raw_accuracy",
        "stage1_raw_balanced_accuracy",
        "stage1_raw_macro_f1",
        "stage1_postprocess_accuracy",
        "stage1_postprocess_balanced_accuracy",
        "stage1_postprocess_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ],
    "sigclip": [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "zero_shot_accuracy",
        "zero_shot_balanced_accuracy",
        "zero_shot_macro_f1",
        "stage1_raw_accuracy",
        "stage1_raw_balanced_accuracy",
        "stage1_raw_macro_f1",
        "stage1_postprocess_accuracy",
        "stage1_postprocess_balanced_accuracy",
        "stage1_postprocess_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ],
    "dinov3": [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "linear_probe_accuracy",
        "linear_probe_balanced_accuracy",
        "linear_probe_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ],
    "resnet50": [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "linear_probe_accuracy",
        "linear_probe_balanced_accuracy",
        "linear_probe_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ],
}

SUMMARY_ROWS = {
    "clip": [
        ("Phase 0: CLIP Zero-Shot", "zero_shot"),
        ("Phase 1: Stage 1 Fine-Tuned", "stage1"),
        ("Phase 2: Stage 2 Probed", "overall"),
    ],
    "clip_rq2": [
        ("Phase 0: CLIP Zero-Shot", "zero_shot"),
        ("Stage 1: Raw Fine-Tuned", "stage1_raw"),
        ("Stage 1: WiSE/Tau Postprocess", "stage1_postprocess"),
        ("Stage 2: Balanced Probed", "overall"),
    ],
    "sigclip": [
        ("Phase 0: SigCLIP Zero-Shot", "zero_shot"),
        ("Stage 1: Raw Fine-Tuned", "stage1_raw"),
        ("Stage 1: WiSE/Tau Postprocess", "stage1_postprocess"),
        ("Stage 2: Balanced Probed", "overall"),
    ],
    "dinov3": [
        ("Phase 0: DINOv3 Frozen Probe", "linear_probe"),
        ("Phase 1: Stage 1 Fine-Tuned", "stage1"),
        ("Phase 2: Stage 2 Probed", "overall"),
    ],
    "resnet50": [
        ("Phase 0: ResNet50 Frozen Probe", "linear_probe"),
        ("Phase 1: Stage 1 Fine-Tuned", "stage1"),
        ("Phase 2: Stage 2 Probed", "overall"),
    ],
}


def calculate_mean_std(values):
    """Calculate the arithmetic mean and sample standard deviation (ddof=1)."""
    if not values:
        return 0.0, 0.0
    if len(values) < 2:
        return float(np.mean(values)), 0.0
    return float(np.mean(values)), float(np.std(values, ddof=1))


def calculate_file_sha256(file_path, chunk_size=1024 * 1024):
    """Calculate a file SHA-256 digest without loading it entirely into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_output_dir(output_dir, resume=False):
    """Create an artifact root while refusing accidental overwrite."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(
            f"Output directory already contains artifacts: {output_dir}. "
            "Choose a new --output-dir or pass --resume."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_git(args):
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_git_provenance():
    """Collect repository state without mutating the workspace."""
    status = _run_git(["status", "--porcelain", "--untracked-files=all"])
    return {
        "revision": _run_git(["rev-parse", "HEAD"]),
        "branch": _run_git(["branch", "--show-current"]),
        "dirty": bool(status),
        "status_porcelain": status.splitlines() if status else [],
    }


def collect_runtime_provenance():
    """Collect lightweight Python and accelerator metadata."""
    runtime = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch
        import torchvision

        runtime.update({
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        })
    except ImportError:
        runtime["torch_available"] = False
    return runtime


def build_experiment_manifest(
    script,
    seeds,
    extra_args,
    checkpoint_policy,
    split_metadata_path,
    split_paths,
    metric_schema="clip",
):
    """Build a reproducibility manifest for one multi-seed experiment."""
    split_metadata_path = Path(split_metadata_path)
    if not split_metadata_path.exists():
        raise FileNotFoundError(f"Split metadata not found: {split_metadata_path}")

    normalized_split_paths = {
        split_name: Path(split_path)
        for split_name, split_path in split_paths.items()
    }
    for split_name, split_path in normalized_split_paths.items():
        if not split_path.exists():
            raise FileNotFoundError(f"{split_name} split CSV not found: {split_path}")

    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(script),
        "seeds": list(seeds),
        "extra_args": list(extra_args),
        "checkpoint_policy": checkpoint_policy,
        "metric_schema": metric_schema,
        "split_provenance": {
            "metadata_path": str(split_metadata_path),
            "metadata_sha256": calculate_file_sha256(split_metadata_path),
            "metadata": json.loads(split_metadata_path.read_text(encoding="utf-8")),
            "split_files": {
                split_name: str(split_path)
                for split_name, split_path in normalized_split_paths.items()
            },
            "split_files_sha256": {
                split_name: calculate_file_sha256(split_path)
                for split_name, split_path in normalized_split_paths.items()
            },
        },
        "git": collect_git_provenance(),
        "runtime": collect_runtime_provenance(),
    }


def write_experiment_manifest(output_dir, manifest, resume=False):
    """Persist experiment provenance and verify it before resuming."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "experiment_manifest.json"
    snapshot_path = output_dir / "split_metadata_snapshot.json"

    if resume:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Cannot resume without {manifest_path}")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        comparable_keys = [
            "script",
            "seeds",
            "extra_args",
            "checkpoint_policy",
            "metric_schema",
            "split_provenance",
        ]
        for key in comparable_keys:
            if existing.get(key) != manifest.get(key):
                raise ValueError(f"Cannot resume: experiment provenance changed for {key}")
        return manifest_path

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    snapshot_path.write_text(
        json.dumps(manifest["split_provenance"]["metadata"], indent=2),
        encoding="utf-8",
    )
    return manifest_path


def aggregate_seed_results(output_dir, seeds, metric_schema="clip"):
    """Aggregate metrics only when every requested seed is complete."""
    output_dir = Path(output_dir)
    metric_keys = METRIC_SCHEMAS[metric_schema]
    collected = {metric_key: [] for metric_key in metric_keys}

    for seed in seeds:
        seed_file = output_dir / f"seed_{seed}" / "metrics.json"
        if not seed_file.exists():
            raise FileNotFoundError(f"Metrics file not found for seed {seed}: {seed_file}")

        data = json.loads(seed_file.read_text(encoding="utf-8"))
        for metric_key in metric_keys:
            if metric_key not in data:
                raise KeyError(f"Metric {metric_key!r} missing for seed {seed}: {seed_file}")
            collected[metric_key].append(data[metric_key])

    summary = {}
    for metric_key, values in collected.items():
        mean, std = calculate_mean_std(values)
        summary[metric_key] = {"mean": mean, "std": std, "values": values}

    summary["_metadata"] = {
        "requested_seeds": list(seeds),
        "completed_seeds": list(seeds),
        "seed_count": len(seeds),
    }
    summary_path = output_dir / f"summary_{len(seeds)}_seeds.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nConsolidated statistical summary saved to: {summary_path}")
    return summary


def should_run_seed(seed_output_dir, resume=False):
    """Determine whether a seed is new, complete, or unsafe to overwrite."""
    seed_output_dir = Path(seed_output_dir)
    if not seed_output_dir.exists() or not any(seed_output_dir.iterdir()):
        return True
    if resume and (seed_output_dir / "metrics.json").exists():
        return False
    raise FileExistsError(
        f"Seed output directory already contains partial artifacts: {seed_output_dir}. "
        "Archive or remove that seed directory before rerunning it."
    )


def make_console_safe(line):
    """Escape non-ASCII child output so Windows conda wrappers cannot crash."""
    return line.encode("ascii", errors="backslashreplace").decode("ascii")


def run_seed(script, output_dir, seed, extra_args, checkpoint_policy, split_metadata_path, split_paths):
    """Run one seed while teeing stdout into a persistent log."""
    output_dir = Path(output_dir)
    seed_output_dir = output_dir / f"seed_{seed}"
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"seed_{seed}.log"

    cmd = [
        sys.executable,
        str(script),
        "--seed",
        str(seed),
        "--output-dir",
        str(seed_output_dir),
        "--checkpoint-policy",
        checkpoint_policy,
        "--split-metadata",
        str(split_metadata_path),
        "--train-csv",
        str(split_paths["train"]),
        "--val-csv",
        str(split_paths["val"]),
        "--test-csv",
        str(split_paths["test"]),
        *extra_args,
    ]
    print(f"Executing command: {' '.join(cmd)}")

    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if process.stdout:
            for line in process.stdout:
                sys.stdout.write(make_console_safe(line))
                sys.stdout.flush()
                log_handle.write(line)
                log_handle.flush()
        process.wait()

    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)
    metrics_path = seed_output_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Training completed without metrics for seed {seed}: {metrics_path}")
    return metrics_path


def print_summary_table(summary, metric_schema="clip"):
    """Print a compact human-readable result table."""
    print("\n" + "=" * 105)
    print(" " * 24 + "MULTI-SEED EXPERIMENT SUMMARY")
    print("=" * 105)
    print(f"{'Phase / Model Phase':<35} | {'Top-1 Accuracy (%)':<20} | {'Balanced Accuracy (%)':<20} | {'Macro-F1 (%)':<20}")
    print("-" * 105)

    for label, prefix in SUMMARY_ROWS[metric_schema]:
        accuracy_key = f"{prefix}_accuracy" if prefix != "overall" else "overall_accuracy"
        balanced_key = f"{prefix}_balanced_accuracy" if prefix != "overall" else "balanced_accuracy"
        f1_key = f"{prefix}_macro_f1" if prefix != "overall" else "macro_f1"
        accuracy = f"{summary[accuracy_key]['mean']:.2f}% +/- {summary[accuracy_key]['std']:.2f}%"
        balanced = f"{summary[balanced_key]['mean']:.2f}% +/- {summary[balanced_key]['std']:.2f}%"
        macro_f1 = f"{summary[f1_key]['mean']:.2f}% +/- {summary[f1_key]['std']:.2f}%"
        print(f"{label:<35} | {accuracy:<20} | {balanced:<20} | {macro_f1:<20}")
    print("=" * 105)


def main():
    parser = argparse.ArgumentParser(description="TLU States paper-v1 multi-seed coordinator")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="List of seeds to run")
    parser.add_argument("--script", type=str, default="experiments/clip_baseline_2stage.py", help="Path to training script")
    parser.add_argument("--output-dir", type=str, required=True, help="New directory for isolated experiment artifacts")
    parser.add_argument("--checkpoint-policy", choices=["none", "stage2", "both"], default="none", help="Checkpoint retention policy for each seed")
    parser.add_argument("--split-metadata", type=str, default="artifacts/splits/split_metadata.json", help="Split metadata snapshot to attach")
    parser.add_argument("--train-csv", type=str, default="artifacts/splits/train.csv", help="Train split CSV")
    parser.add_argument("--val-csv", type=str, default="artifacts/splits/val.csv", help="Validation split CSV")
    parser.add_argument("--test-csv", type=str, default="artifacts/splits/test.csv", help="Test split CSV")
    parser.add_argument("--resume", action="store_true", help="Resume only if experiment provenance is unchanged")
    parser.add_argument("--metric-schema", choices=sorted(METRIC_SCHEMAS), default="clip", help="Metric contract produced by the training script")
    args, extra_args = parser.parse_known_args()

    output_dir = prepare_output_dir(args.output_dir, resume=args.resume)
    split_paths = {
        "train": Path(args.train_csv),
        "val": Path(args.val_csv),
        "test": Path(args.test_csv),
    }
    manifest = build_experiment_manifest(
        script=args.script,
        seeds=args.seeds,
        extra_args=extra_args,
        checkpoint_policy=args.checkpoint_policy,
        split_metadata_path=args.split_metadata,
        split_paths=split_paths,
        metric_schema=args.metric_schema,
    )
    write_experiment_manifest(output_dir, manifest, resume=args.resume)

    print("=" * 70)
    print("TLU States paper-v1 multi-seed coordinator starting.")
    print(f"Target script: {args.script}")
    print(f"Seeds: {args.seeds}")
    print(f"Output directory: {output_dir}")
    print(f"Checkpoint policy: {args.checkpoint_policy}")
    print(f"Additional training arguments: {extra_args}")
    print("=" * 70)

    for index, seed in enumerate(args.seeds, start=1):
        seed_output_dir = output_dir / f"seed_{seed}"
        if not should_run_seed(seed_output_dir, resume=args.resume):
            print(f"\n[Run {index}/{len(args.seeds)}] Seed {seed} already complete. Skipping.")
            continue

        print(f"\n[Run {index}/{len(args.seeds)}] Training and evaluating seed {seed}...")
        run_seed(
            script=args.script,
            output_dir=output_dir,
            seed=seed,
            extra_args=extra_args,
            checkpoint_policy=args.checkpoint_policy,
            split_metadata_path=args.split_metadata,
            split_paths=split_paths,
        )
        print(f"Seed {seed} completed: {seed_output_dir}")

    summary = aggregate_seed_results(output_dir, args.seeds, metric_schema=args.metric_schema)
    print_summary_table(summary, metric_schema=args.metric_schema)


if __name__ == "__main__":
    main()
