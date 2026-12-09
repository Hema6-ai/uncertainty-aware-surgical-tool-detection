"""Merges the two batched Kaggle GPU runs of run_instrument_sensitivity_kaggle.py (one per
checkpoint-upload batch, split because the full 540-checkpoint set exceeded this Kaggle
account's private-dataset quota in one upload) into a single sensitivity_results.json, the
file run_instrument_sensitivity_analysis.py expects.

For each task_id, keeps whichever batch's record does not have {"error": "missing_checkpoint"}.
If both batches are missing it (should not happen -- every checkpoint is in exactly one batch),
or both have it, that is reported as a real gap rather than silently dropped.
"""
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def main():
    if len(sys.argv) != 3:
        print("usage: merge_sensitivity_batches.py <batch0.json> <batch1.json>")
        sys.exit(1)

    batch0 = json.load(open(sys.argv[1]))
    batch1 = json.load(open(sys.argv[2]))

    all_ids = set(batch0) | set(batch1)
    merged = {}
    both_missing, both_present = [], []
    for tid in all_ids:
        r0 = batch0.get(tid)
        r1 = batch1.get(tid)
        r0_ok = r0 is not None and "error" not in r0
        r1_ok = r1 is not None and "error" not in r1
        if r0_ok and r1_ok:
            both_present.append(tid)
            merged[tid] = r0
        elif r0_ok:
            merged[tid] = r0
        elif r1_ok:
            merged[tid] = r1
        else:
            both_missing.append(tid)
            merged[tid] = r0 if r0 is not None else r1

    out_path = os.path.join(RESULTS_DIR, "sensitivity_results.json")
    with open(out_path, "w") as f:
        json.dump(merged, f)

    print(f"Merged {len(merged)} tasks -> {out_path}")
    print(f"  present in both batches (unexpected overlap): {len(both_present)}")
    print(f"  missing from both batches (real gap): {len(both_missing)}")
    if both_missing:
        print("  gap task_ids:", both_missing[:20], "..." if len(both_missing) > 20 else "")


if __name__ == "__main__":
    main()
