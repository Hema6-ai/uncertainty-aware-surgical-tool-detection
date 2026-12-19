"""Recovers inner-val (confidence, IoU) predictions for every already-trained checkpoint.

train_eval_run.py computes these during training (to pick tau) but only keeps the derived
tau/youden_j in the result JSON -- the raw inner_val predictions themselves were discarded.
Temperature scaling and split-conformal calibration (PREREG.md's "Uncertainty methods
compared") both need to be *fit* on that inner_val set, never on the held-out test
sequence, so this script reconstructs it.

This is inference only (no training, no gradient steps) -- safe to run locally on CPU
against the already-archived checkpoints. The inner_val/inner_train split is deterministic
given the seed (same `random.Random(seed).shuffle` as train_eval_run.py's run()), so this
exactly reproduces what the original Kaggle run would have seen, without needing a GPU.

Output: one sidecar JSON per existing result JSON, named innerval_<same filename>, written
next to it, containing {"inner_val_predictions": [{"filename","sequence","confidence","iou"}, ...]}.
"""
import os
import sys
import csv
import json
import random
import re
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval_run import build_fold_dirs, collect_raw_predictions

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
TMP_ROOT = os.path.join(REPO_ROOT, "_tmp_recover_inner_val")

DATASET_ROOTS = {
    "opencas": os.path.join(REPO_ROOT, "data"),
    "endovis": os.path.join(REPO_ROOT, "data_endovis"),
}

CKPT_PATTERN = re.compile(r"^(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.pt$")


def load_manifest(dataset):
    path = os.path.join(DATASET_ROOTS[dataset], "manifest.csv")
    return list(csv.DictReader(open(path)))


def main():
    manifests = {ds: load_manifest(ds) for ds in DATASET_ROOTS}

    # group checkpoints by (dataset, held_out) so build_fold_dirs (expensive image copy)
    # runs once per fold, not once per checkpoint
    ckpt_paths = glob.glob(os.path.join(RESULTS_DIR, "*", "checkpoints", "*.pt"))
    by_fold = {}
    for p in ckpt_paths:
        m = CKPT_PATTERN.match(os.path.basename(p))
        if not m:
            print("UNMATCHED checkpoint name:", p)
            continue
        dataset, held_out, seed, lam, arch = m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5)
        by_fold.setdefault((dataset, held_out), []).append((seed, lam, arch, p))

    print(f"{len(ckpt_paths)} checkpoints across {len(by_fold)} (dataset, held_out) folds")

    n_done, n_skipped, n_missing_result = 0, 0, 0
    for (dataset, held_out), entries in sorted(by_fold.items()):
        manifest_rows = manifests[dataset]
        sequences = sorted({r["sequence"] for r in manifest_rows})
        train_sequences = [s for s in sequences if s != held_out]
        tmp_dir = os.path.join(TMP_ROOT, f"{dataset}_{held_out}")
        print(f"\n=== {dataset} held_out={held_out}: building fold dirs ({len(entries)} checkpoints) ===", flush=True)
        yaml_path, train_rows, val_rows = build_fold_dirs(
            manifest_rows, train_sequences, held_out, DATASET_ROOTS[dataset], tmp_dir)

        for seed, lam, arch, ckpt_path in sorted(entries):
            result_name = f"result_{dataset}_{held_out}_seed{seed}_lam{lam}_{arch}.json"
            result_glob = glob.glob(os.path.join(RESULTS_DIR, "*", result_name))
            if not result_glob:
                print(f"  SKIP (no matching result JSON): {result_name}")
                n_missing_result += 1
                continue
            result_path = result_glob[0]
            out_path = os.path.join(os.path.dirname(result_path), f"innerval_{result_name[len('result_'):]}")
            if os.path.exists(out_path):
                n_skipped += 1
                continue

            # exact same deterministic split as train_eval_run.py run()
            rng = random.Random(seed)
            train_rows_shuffled = train_rows[:]
            rng.shuffle(train_rows_shuffled)
            inner_val_frac = 0.2
            n_inner_val = max(1, int(len(train_rows_shuffled) * inner_val_frac))
            inner_val_rows = train_rows_shuffled[:n_inner_val]

            from ultralytics import YOLO
            model = YOLO(ckpt_path)
            preds = collect_raw_predictions(model, inner_val_rows, DATASET_ROOTS[dataset], tmp_dir, "train")
            with open(out_path, "w") as f:
                json.dump({"dataset": dataset, "held_out_sequence": held_out, "seed": seed,
                            "label_smoothing_lambda": lam, "arch": arch,
                            "inner_val_predictions": preds}, f, indent=2)
            n_done += 1
            print(f"  done: {dataset} {held_out} seed{seed} lam{lam} -> {len(preds)} inner_val preds", flush=True)

    print(f"\n=== DONE: {n_done} written, {n_skipped} already existed, {n_missing_result} missing result JSON ===")


if __name__ == "__main__":
    main()
