"""Enumerates the full experiment grid from PREREG.md and estimates GPU-hours, so the
estimate can be shown to the author before any batch is launched on Kaggle (hard rule:
"tell me the estimated GPU hours before launching each batch").

This does NOT run anything -- it only prints/returns the planned run list and a time
estimate based on a user-supplied per-epoch seconds figure (measured from a real timing
probe on Kaggle, not guessed).
"""
import json

SEEDS = [7, 13, 42, 99, 777]
LAMBDAS = [0.0, 0.05, 0.1, 0.2]  # 0.0 = baseline / no smoothing (the real control)
ARCHS = ["yolov8s"]  # yolov8m added as a second pass if GPU-hour budget allows
OPENCAS_SEQUENCES = ["OP1", "OP2", "OP3", "OP4"]
EPOCHS = 150


def build_grid(dataset, sequences):
    runs = []
    for held_out in sequences:
        for seed in SEEDS:
            for lam in LAMBDAS:
                for arch in ARCHS:
                    runs.append({
                        "dataset": dataset, "held_out": held_out, "seed": seed,
                        "lam": lam, "arch": arch, "epochs": EPOCHS,
                    })
    return runs


def estimate_hours(n_runs, seconds_per_epoch, epochs=EPOCHS, eval_overhead_frac=0.15):
    total_seconds = n_runs * epochs * seconds_per_epoch * (1 + eval_overhead_frac)
    return total_seconds / 3600


if __name__ == "__main__":
    opencas_runs = build_grid("opencas", OPENCAS_SEQUENCES)
    print(f"OpenCAS grid: {len(opencas_runs)} runs "
          f"({len(OPENCAS_SEQUENCES)} folds x {len(SEEDS)} seeds x {len(LAMBDAS)} lambdas x {len(ARCHS)} archs)")

    # Placeholder estimate pending a real Kaggle timing probe (T4/P100 GPU).
    # YOLOv8s on ~100-120 images/epoch at 640px typically runs several seconds/epoch on a
    # T4 -- this number MUST be replaced with a measured value before launching the full
    # grid, per the hard rule against guessed GPU-hour estimates.
    for guess_spe in [3, 5, 8]:
        print(f"  @ {guess_spe}s/epoch (UNVERIFIED GUESS): "
              f"{estimate_hours(len(opencas_runs), guess_spe):.1f} GPU-hours")

    with open("experiment_grid_opencas.json", "w") as f:
        json.dump(opencas_runs, f, indent=2)
    print("Wrote experiment_grid_opencas.json (not yet run)")
