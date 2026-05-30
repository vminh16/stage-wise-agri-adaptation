import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

def calculate_mean_std(values):
    """Calculate the arithmetic mean and sample standard deviation (ddof=1)."""
    if not values:
        return 0.0, 0.0
    if len(values) < 2:
        return float(np.mean(values)), 0.0
    return float(np.mean(values)), float(np.std(values, ddof=1))

def aggregate_seed_results(output_dir, seeds):
    """Aggregate individual seed metrics into a consolidated Mean ± Std summary."""
    output_dir = Path(output_dir)
    collected = {
        "overall_accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "zero_shot_accuracy": [],
        "zero_shot_balanced_accuracy": [],
        "zero_shot_macro_f1": [],
        "stage1_accuracy": [],
        "stage1_balanced_accuracy": [],
        "stage1_macro_f1": []
    }
    
    for seed in seeds:
        seed_file = output_dir / f"seed_{seed}" / "metrics.json"
        if not seed_file.exists():
            print(f"Warning: Metrics file not found for seed {seed} at {seed_file}. Skipping.")
            continue
            
        with open(seed_file, "r") as f:
            data = json.load(f)
            for k in collected.keys():
                if k in data:
                    collected[k].append(data[k])
                    
    # Calculate stats
    summary = {}
    for k, vals in collected.items():
        if vals:
            mean, std = calculate_mean_std(vals)
            summary[k] = {"mean": mean, "std": std, "values": vals}
        else:
            summary[k] = {"mean": 0.0, "std": 0.0, "values": []}
            
    # Write aggregated summary json
    summary_path = output_dir / "summary_5_seeds.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
        
    print(f"\nConsolidated statistical summary successfully saved to: {summary_path}")
    return summary

def main():
    parser = argparse.ArgumentParser(description="TLU States Agricultural Multi-seed Coordinator")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="List of seeds to run")
    parser.add_argument("--script", type=str, default="experiments/clip_baseline_2stage.py", help="Path to training script")
    parser.add_argument("--output-dir", type=str, default="artifacts/results/clip_baseline", help="Directory to save results")
    
    # Parse known args and capture unknown args to pass directly to clip_baseline_2stage.py
    args, extra_args = parser.parse_known_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print(f"TLU States Multi-seed Coordinator starting.")
    print(f"Target script: {args.script}")
    print(f"Seeds to evaluate: {args.seeds}")
    print(f"Additional arguments passed to script: {extra_args}")
    print("=" * 70)
    
    # Execute training sequentially for each seed
    for idx, seed in enumerate(args.seeds):
        print(f"\n[Run {idx+1}/{len(args.seeds)}] Training & Evaluating Seed {seed}...")
        
        seed_output_dir = output_dir / f"seed_{seed}"
        
        # Build command: python <script> --seed <seed> --output-dir <seed_output_dir> + <extra_args>
        cmd = [
            sys.executable,
            args.script,
            "--seed", str(seed),
            "--output-dir", str(seed_output_dir)
        ] + extra_args
        
        print(f"Executing command: {' '.join(cmd)}")
        
        # Run subprocess and stream output to console
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        # Read and print output in real-time
        if process.stdout:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                
        process.wait()
        
        if process.returncode != 0:
            print(f"\nError: Training failed for seed {seed} with return code {process.returncode}.", file=sys.stderr)
            sys.exit(process.returncode)
            
        print(f"Seed {seed} completed successfully. Results saved in: {seed_output_dir}")
        
    # Aggregate and calculate statistics
    summary = aggregate_seed_results(args.output_dir, args.seeds)
    
    # Print a publication-ready ASCII table
    print("\n" + "="*80)
    print(" " * 20 + "BẢNG KẾT QUẢ NGHIÊN CỨU (PUBLICATION-READY REPORT)")
    print("="*80)
    print(f"{'Phase / Model Phase':<35} | {'Top-1 Accuracy (%)':<20} | {'Balanced Accuracy (%)':<20} | {'Macro-F1 (%)':<20}")
    print("-" * 105)
    
    zs_acc = f"{summary['zero_shot_accuracy']['mean']:.2f}% ± {summary['zero_shot_accuracy']['std']:.2f}%"
    zs_bal = f"{summary['zero_shot_balanced_accuracy']['mean']:.2f}% ± {summary['zero_shot_balanced_accuracy']['std']:.2f}%"
    zs_mac = f"{summary['zero_shot_macro_f1']['mean']:.2f}% ± {summary['zero_shot_macro_f1']['std']:.2f}%"
    print(f"{'Phase 0: CLIP Zero-Shot Baseline':<35} | {zs_acc:<20} | {zs_bal:<20} | {zs_mac:<20}")
    
    st1_acc = f"{summary['stage1_accuracy']['mean']:.2f}% ± {summary['stage1_accuracy']['std']:.2f}%"
    st1_bal = f"{summary['stage1_balanced_accuracy']['mean']:.2f}% ± {summary['stage1_balanced_accuracy']['std']:.2f}%"
    st1_mac = f"{summary['stage1_macro_f1']['mean']:.2f}% ± {summary['stage1_macro_f1']['std']:.2f}%"
    print(f"{'Phase 1: Stage 1 Fine-Tuned (Adapt)':<35} | {st1_acc:<20} | {st1_bal:<20} | {st1_mac:<20}")
    
    st2_acc = f"{summary['overall_accuracy']['mean']:.2f}% ± {summary['overall_accuracy']['std']:.2f}%"
    st2_bal = f"{summary['balanced_accuracy']['mean']:.2f}% ± {summary['balanced_accuracy']['std']:.2f}%"
    st2_mac = f"{summary['macro_f1']['mean']:.2f}% ± {summary['macro_f1']['std']:.2f}%"
    print(f"{'Phase 2: Stage 2 Probed (Final)':<35} | {st2_acc:<20} | {st2_bal:<20} | {st2_mac:<20}")
    print("="*80)
    print("Success! Statistical reports are generated and ready for analysis.")

if __name__ == "__main__":
    main()
