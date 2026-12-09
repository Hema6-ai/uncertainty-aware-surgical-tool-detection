"""Phase 5b item C: per-held-out-sequence conformal coverage breakdown, plus one
sequence-aware (Mondrian) conformal calibration variant tried against the undercoverage
PREREG already flagged.

Reads study/results/*/result_*.json (test_predictions) and the matching
study/results/*/innerval_*.json (inner_val_predictions, with each prediction's own
"sequence" field -- which training sequence it came from) written by recover_inner_val.py.
Read-only, no new inference.

Output: study/results/conformal_per_sequence.json (per-cell global vs. Mondrian coverage)
and study/results/conformal_per_sequence_summary.csv (aggregated by held-out sequence).
"""
import os
import sys
import json
import glob
import csv
import re
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uncertainty_methods as U

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

RESULT_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")
ALPHA = 0.1


def main():
    rows = []
    n_no_innerval = 0
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json")):
        fname = os.path.basename(path)
        m = RESULT_PATTERN.match(fname)
        if not m:
            continue
        dataset, held_out, seed, lam, arch = m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5)

        innerval_path = os.path.join(os.path.dirname(path), f"innerval_{fname[len('result_'):]}")
        if not os.path.exists(innerval_path):
            n_no_innerval += 1
            continue

        result = json.load(open(path))
        inner_val = json.load(open(innerval_path))["inner_val_predictions"]

        test_preds = result["test_predictions"]
        test_confs = np.array([p["confidence"] for p in test_preds])
        test_ious = np.array([p["iou"] for p in test_preds])

        iv_confs = np.array([p["confidence"] for p in inner_val])
        iv_ious = np.array([p["iou"] for p in inner_val])
        iv_sequences = np.array([p["sequence"] for p in inner_val])
        n_train_sequences = len(set(iv_sequences.tolist()))

        tau_global = U.conformal_calibrate(iv_confs, iv_ious, alpha=ALPHA)
        tau_mondrian = U.conformal_calibrate_mondrian(iv_confs, iv_ious, iv_sequences, alpha=ALPHA)

        cov_global, n_acc_global = (U.conformal_empirical_coverage(test_confs, test_ious, tau_global)
                                      if tau_global is not None else (None, 0))
        cov_mondrian, n_acc_mondrian = (U.conformal_empirical_coverage(test_confs, test_ious, tau_mondrian)
                                          if tau_mondrian is not None else (None, 0))

        rows.append({
            "dataset": dataset, "held_out_sequence": held_out, "seed": seed,
            "label_smoothing_lambda": lam, "arch": arch, "n_train_sequences": n_train_sequences,
            "tau_global": tau_global, "coverage_global": cov_global, "n_accepted_global": n_acc_global,
            "tau_mondrian": tau_mondrian, "coverage_mondrian": cov_mondrian, "n_accepted_mondrian": n_acc_mondrian,
        })

    print(f"Computed conformal coverage for {len(rows)} cells ({n_no_innerval} skipped, no inner_val)")

    out_path = os.path.join(RESULTS_DIR, "conformal_per_sequence.json")
    with open(out_path, "w") as f:
        json.dump({"nominal_coverage_target": 1 - ALPHA, "per_cell": rows}, f, indent=2)
    print(f"Wrote {out_path}")

    # Aggregate by held_out sequence (across seeds x lambdas), per arch
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["held_out_sequence"], r["arch"])].append(r)

    summary_path = os.path.join(RESULTS_DIR, "conformal_per_sequence_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "held_out_sequence", "arch", "n_cells",
                     "coverage_global_mean", "coverage_global_std",
                     "coverage_mondrian_mean", "coverage_mondrian_std",
                     "mondrian_minus_global"])
        for gkey, grows in sorted(groups.items()):
            dataset, held_out, arch = gkey
            cg = [r["coverage_global"] for r in grows if r["coverage_global"] is not None]
            cm = [r["coverage_mondrian"] for r in grows if r["coverage_mondrian"] is not None]
            cg_m = float(np.mean(cg)) if cg else None
            cm_m = float(np.mean(cm)) if cm else None
            diff = (cm_m - cg_m) if (cg_m is not None and cm_m is not None) else None
            w.writerow([dataset, held_out, arch, len(grows), cg_m,
                         float(np.std(cg)) if cg else None, cm_m,
                         float(np.std(cm)) if cm else None, diff])
    print(f"Wrote {summary_path}")

    # Overall verdict: does the Mondrian variant help, pooled across everything?
    all_global = [r["coverage_global"] for r in rows if r["coverage_global"] is not None]
    all_mondrian = [r["coverage_mondrian"] for r in rows if r["coverage_mondrian"] is not None]
    paired = [(r["coverage_global"], r["coverage_mondrian"]) for r in rows
              if r["coverage_global"] is not None and r["coverage_mondrian"] is not None]
    print(f"\nGlobal conformal:   mean coverage = {np.mean(all_global):.4f} (target {1-ALPHA})")
    print(f"Mondrian conformal: mean coverage = {np.mean(all_mondrian):.4f} (target {1-ALPHA})")
    if paired:
        diffs = [m - g for g, m in paired]
        n_improved = sum(1 for d in diffs if d > 0)
        n_same = sum(1 for d in diffs if d == 0)
        n_worse = sum(1 for d in diffs if d < 0)
        print(f"Paired (n={len(paired)}): Mondrian improved coverage in {n_improved}, "
              f"unchanged in {n_same}, worse in {n_worse}. Mean paired diff = {np.mean(diffs):.4f}")


if __name__ == "__main__":
    main()
