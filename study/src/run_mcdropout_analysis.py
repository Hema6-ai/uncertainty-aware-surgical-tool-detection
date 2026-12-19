"""Compares MC-Dropout's own uncertainty signal (PREREG.md, 'Uncertainty methods compared')
against the native single-pass confidence it was derived from, for the same underlying
(dataset, held_out, seed) checkpoint fold.

Reads study/results/*/result_mcdropout_<dataset>_<held_out>_seed<seed>_<arch>.json (written
by the MC-Dropout grid's training kernel -- test_predictions already carry "confidence" (the
mean over mc_dropout_n_samples stochastic forward passes), "mc_dropout_clean_confidence"
(single deterministic pass, dropout disabled) and "mc_dropout_variance" (variance across the
stochastic passes) per image) and the matching native yolov8s result at lam=0.0 for the same
(dataset, held_out, seed) from study/results/*/result_<dataset>_<held_out>_seed<seed>_lam0.0_yolov8s.json.
Pure post-hoc numerical analysis -- no checkpoints touched, no inference re-run.

Three candidate uncertainty scores are compared against the native lam=0.0 baseline, all on
the exact same test images/boxes (MC-Dropout's own grid trained one model per fold, same
architecture/epoch budget as the native lam=0.0 cell for that fold):
  1. mcd_mean_conf   -- the MC-Dropout run's own mean-of-10-passes confidence, used the same
                        way native confidence is (does averaging over stochastic passes alone
                        already help, independent of using the variance signal at all?)
  2. mcd_clean_conf  -- the MC-Dropout run's deterministic (dropout disabled) pass -- a
                        same-training-run control, isolating "did training under dropout
                        change the learned confidence" from "does averaging help"
  3. mcd_neg_variance -- score = -mc_dropout_variance (low variance = confident = should rank
                         high); the genuinely new uncertainty signal MC-Dropout provides that
                         a single deterministic pass cannot produce at all

Output: study/results/mcdropout_analysis.json (per-cell numbers for all four scores) and
study/results/mcdropout_analysis_summary.csv (mean +/- std across seeds, per dataset x
held_out).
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
import metrics as M

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

MCD_PATTERN = re.compile(r"^result_mcdropout_(opencas|endovis)_(.+?)_seed(\d+)_(yolov8[sm])\.json$")
NATIVE_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam0\.0_(yolov8[sm])\.json$")


def load_mcdropout_cells():
    cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_mcdropout_*.json")):
        fname = os.path.basename(path)
        m = MCD_PATTERN.match(fname)
        if not m:
            continue
        dataset, held_out, seed, arch = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        cells[(dataset, held_out, seed, arch)] = json.load(open(path))
    return cells


def load_native_lam0_cells():
    cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*lam0.0*.json")):
        fname = os.path.basename(path)
        m = NATIVE_PATTERN.match(fname)
        if not m:
            continue
        dataset, held_out, seed, arch = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        cells[(dataset, held_out, seed, arch)] = json.load(open(path))
    return cells


def scores_for_cell(mcd_result):
    preds = mcd_result["test_predictions"]
    ious = np.array([p["iou"] for p in preds])
    mcd_mean_conf = np.array([p["confidence"] for p in preds])
    mcd_clean_conf = np.array([p["mc_dropout_clean_confidence"] for p in preds])
    mcd_variance = np.array([p["mc_dropout_variance"] for p in preds])
    neg_variance = -mcd_variance

    def metrics_for(score):
        auroc = M.error_detection_auroc(score, ious)
        ece = M.detection_aware_ece(score, ious)[0] if np.all(score >= 0) and np.all(score <= 1) else None
        brier = M.brier_score(score, ious) if np.all(score >= 0) and np.all(score <= 1) else None
        return auroc, ece, brier

    mcd_mean_auroc, mcd_mean_ece, mcd_mean_brier = metrics_for(mcd_mean_conf)
    mcd_clean_auroc, mcd_clean_ece, mcd_clean_brier = metrics_for(mcd_clean_conf)
    # variance is not a probability -- AUROC only (ECE/Brier need a [0,1] calibrated score)
    neg_var_auroc = M.error_detection_auroc(neg_variance, ious)

    return {
        "n_test": len(preds),
        "mcd_mean_conf_auroc": mcd_mean_auroc, "mcd_mean_conf_ece": mcd_mean_ece,
        "mcd_mean_conf_brier": mcd_mean_brier,
        "mcd_clean_conf_auroc": mcd_clean_auroc, "mcd_clean_conf_ece": mcd_clean_ece,
        "mcd_clean_conf_brier": mcd_clean_brier,
        "mcd_neg_variance_auroc": neg_var_auroc,
    }


def native_baseline_auroc(native_result):
    preds = native_result["test_predictions"]
    confs = np.array([p["confidence"] for p in preds])
    ious = np.array([p["iou"] for p in preds])
    return M.error_detection_auroc(confs, ious)


def main():
    mcd_cells = load_mcdropout_cells()
    native_cells = load_native_lam0_cells()
    print(f"Loaded {len(mcd_cells)} MC-Dropout cells, {len(native_cells)} native lam=0.0 cells")

    per_run_rows = []
    n_missing_native = 0
    for key, mcd_result in sorted(mcd_cells.items()):
        dataset, held_out, seed, arch = key
        scores = scores_for_cell(mcd_result)
        native = native_cells.get(key)
        native_auroc = native_baseline_auroc(native) if native is not None else None
        if native is None:
            n_missing_native += 1
        per_run_rows.append({
            "dataset": dataset, "held_out_sequence": held_out, "seed": seed, "arch": arch,
            "native_lam0_auroc": native_auroc, **scores,
        })

    if n_missing_native:
        print(f"WARNING: {n_missing_native} MC-Dropout cells have no matching native lam=0.0 "
              f"baseline (same dataset/held_out/seed/arch) -- native_lam0_auroc is null for those")

    out_path = os.path.join(RESULTS_DIR, "mcdropout_analysis.json")
    with open(out_path, "w") as f:
        json.dump({"per_run": per_run_rows}, f, indent=2)
    print(f"Wrote {out_path}: {len(per_run_rows)} rows")

    # summary: mean +/- std across seeds, grouped by dataset x held_out
    groups = defaultdict(list)
    for r in per_run_rows:
        groups[(r["dataset"], r["held_out_sequence"])].append(r)

    summary_path = os.path.join(RESULTS_DIR, "mcdropout_analysis_summary.csv")
    fields = ["dataset", "held_out_sequence", "n_seeds",
              "native_lam0_auroc_mean", "native_lam0_auroc_std",
              "mcd_mean_conf_auroc_mean", "mcd_mean_conf_auroc_std",
              "mcd_clean_conf_auroc_mean", "mcd_clean_conf_auroc_std",
              "mcd_neg_variance_auroc_mean", "mcd_neg_variance_auroc_std",
              "mcd_mean_conf_ece_mean", "mcd_mean_conf_ece_std"]
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for gkey, rows in sorted(groups.items()):
            dataset, held_out = gkey
            def mean_std(field):
                vals = [r[field] for r in rows if r.get(field) is not None]
                if not vals:
                    return None, None
                return float(np.mean(vals)), float(np.std(vals))
            na_m, na_s = mean_std("native_lam0_auroc")
            mm_m, mm_s = mean_std("mcd_mean_conf_auroc")
            mc_m, mc_s = mean_std("mcd_clean_conf_auroc")
            nv_m, nv_s = mean_std("mcd_neg_variance_auroc")
            me_m, me_s = mean_std("mcd_mean_conf_ece")
            w.writerow([dataset, held_out, len(rows), na_m, na_s, mm_m, mm_s, mc_m, mc_s,
                         nv_m, nv_s, me_m, me_s])
    print(f"Wrote {summary_path}: {len(groups)} groups")


if __name__ == "__main__":
    main()
