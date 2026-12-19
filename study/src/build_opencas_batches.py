"""Builds the full OpenCAS grid (4 sequences x 5 seeds x 4 lambdas = 80 runs, YOLOv8s,
150 epochs) and splits it into Kaggle-session-sized batches, using the REAL measured
11.29 s/epoch (Tesla T4, probe kernel) -- not a guess.
"""
import json
import math
import os

SEEDS = [7, 13, 42, 99, 777]
LAMBDAS = [0.0, 0.05, 0.1, 0.2]
SEQUENCES = ["OP1", "OP2", "OP3", "OP4"]
EPOCHS = 150
ARCH = "yolov8s"

SEC_PER_EPOCH = 11.29  # measured, Tesla T4, probe kernel
OVERHEAD = 1.15
MAX_BATCH_HOURS = 8.5  # safely under a typical ~9h Kaggle GPU session cap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/


def build_grid():
    runs = []
    for held_out in SEQUENCES:
        for seed in SEEDS:
            for lam in LAMBDAS:
                runs.append({
                    "dataset": "opencas", "held_out": held_out, "seed": seed,
                    "lam": lam, "arch": ARCH, "epochs": EPOCHS,
                })
    return runs


def seconds_per_run():
    return EPOCHS * SEC_PER_EPOCH * OVERHEAD


def split_batches(runs):
    spr = seconds_per_run()
    runs_per_batch = max(1, int((MAX_BATCH_HOURS * 3600) / spr))
    batches = [runs[i:i + runs_per_batch] for i in range(0, len(runs), runs_per_batch)]
    return batches, runs_per_batch


if __name__ == "__main__":
    runs = build_grid()
    batches, runs_per_batch = split_batches(runs)
    total_hours = len(runs) * seconds_per_run() / 3600

    print(f"Total runs: {len(runs)}")
    print(f"Seconds/run: {seconds_per_run():.0f} ({seconds_per_run()/60:.1f} min)")
    print(f"Runs/batch: {runs_per_batch}")
    print(f"Number of batches: {len(batches)}")
    print(f"Total estimated GPU-hours: {total_hours:.1f}")
    for i, b in enumerate(batches):
        print(f"  Batch {i}: {len(b)} runs, ~{len(b)*seconds_per_run()/3600:.2f} GPU-hours")

    out_dir = os.path.join(HERE, "kaggle", "train_kernel", "batches")
    os.makedirs(out_dir, exist_ok=True)
    for i, b in enumerate(batches):
        with open(os.path.join(out_dir, f"batch_{i}.json"), "w") as f:
            json.dump(b, f, indent=2)
    print(f"\nWrote {len(batches)} batch files to {out_dir}")
