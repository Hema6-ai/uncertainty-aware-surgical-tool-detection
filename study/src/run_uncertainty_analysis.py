"""Compares uncertainty methods (PREREG.md, 'Uncertainty methods compared (Phase 2)') on the
already-trained grid: native confidence, temperature scaling (fit on inner_val only), split
conformal (fit on inner_val only, sequence-grouped -- calibrated on train-fold sequences,
evaluated on the truly held-out test sequence), and deep ensemble of the 5 seeds.

Everything here is read-only over study/results/*/result_*.json (native test predictions,
already written by train_eval_run.py) and study/results/*/innerval_*.json (written by
recover_inner_val.py). No checkpoints are touched, no inference is re-run -- this script is
pure post-hoc numerical analysis so every number traces back to those two sets of files.

Deep ensemble design decision (not fully specified by the one-line PREREG.md entry, so
recorded here): for each test image, the 5 same-fold same-lambda seeds already produced an
independent (confidence, IoU) pair on that image (each seed's own predicted box). The
ensemble's confidence is the mean of the 5 seeds' confidence (standard deep-ensemble
averaging). The ensemble's "final answer" IoU is taken from whichever seed had the highest
confidence on that image (confidence-weighted selection among the 5 candidate boxes) -- a
defensible, fully reproducible-from-existing-data ensembling rule that needed no new
inference, since box coordinates themselves were never persisted (only the scalar
confidence/IoU of each seed's single highest-confidence box).

Output: study/results/uncertainty_analysis.json (per-cell numbers) and
study/results/uncertainty_analysis_summary.csv (mean +/- std across seeds, per dataset x
held_out x lambda x method).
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
import uncertainty_methods as U

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

RESULT_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")


def load_all_results():
    cells = {}  # (dataset, held_out, seed, lam, arch) -> {"result": {...}, "inner_val": [...] or None}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json")):
        fname = os.path.basename(path)
        m = RESULT_PATTERN.match(fname)
        if not m:
            continue
        dataset, held_out, seed, lam, arch = m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5)
        result = json.load(open(path))
        innerval_path = os.path.join(os.path.dirname(path), f"innerval_{fname[len('result_'):]}")
        inner_val = None
        if os.path.exists(innerval_path):
            inner_val = json.load(open(innerval_path))["inner_val_predictions"]
        cells[(dataset, held_out, seed, lam, arch)] = {"result": result, "inner_val": inner_val}
    return cells


def per_run_methods(cell):
    """Native + temperature-scaling + split-conformal metrics for one (dataset, held_out,
    seed, lam, arch) cell. Returns None for temp/conformal fields if inner_val wasn't
    recovered yet for this cell (recover_inner_val.py still running)."""
    result = cell["result"]
    test_preds = result["test_predictions"]
    confs = np.array([p["confidence"] for p in test_preds])
    ious = np.array([p["iou"] for p in test_preds])

    out = {
        "n_test": len(test_preds),
        "native_auroc": M.error_detection_auroc(confs, ious),
        "native_ece": M.detection_aware_ece(confs, ious)[0],
        "native_brier": M.brier_score(confs, ious),
    }

    inner_val = cell["inner_val"]
    if inner_val is None:
        out.update({"temp_T": None, "temp_ece": None, "temp_brier": None, "temp_auroc": None,
                     "conformal_tau": None, "conformal_coverage": None, "conformal_n_accepted": None})
        return out

    iv_confs = np.array([p["confidence"] for p in inner_val])
    iv_ious = np.array([p["iou"] for p in inner_val])

    T = U.fit_temperature(iv_confs, iv_ious)
    temp_confs = U.apply_temperature(confs, T)
    out["temp_T"] = T
    out["temp_ece"] = M.detection_aware_ece(temp_confs, ious)[0]
    out["temp_brier"] = M.brier_score(temp_confs, ious)
    # AUROC is invariant under the monotonic sigmoid(logit(.)/T) transform for T>0 -- kept
    # here as an explicit numerical check, not a separate quantity, since it must equal
    # native_auroc exactly (up to float rounding).
    out["temp_auroc"] = M.error_detection_auroc(temp_confs, ious)

    tau_conformal = U.conformal_calibrate(iv_confs, iv_ious, alpha=0.1)
    out["conformal_tau"] = tau_conformal
    if tau_conformal is not None:
        coverage, n_accepted = U.conformal_empirical_coverage(confs, ious, tau_conformal)
        out["conformal_coverage"] = coverage
        out["conformal_n_accepted"] = n_accepted
    else:
        out["conformal_coverage"] = None
        out["conformal_n_accepted"] = None

    return out


def ensemble_methods(cells, dataset, held_out, lam, arch, seeds):
    """Deep ensemble across the given seeds for one (dataset, held_out, lam, arch) cell.
    See module docstring for the ensembling rule."""
    runs = [cells.get((dataset, held_out, s, lam, arch)) for s in seeds]
    if any(r is None for r in runs):
        return None
    test_pred_lists = [r["result"]["test_predictions"] for r in runs]
    n = len(test_pred_lists[0])
    # align by filename (defensive: all seeds evaluate the same held-out sequence, but don't
    # assume list order matches without checking)
    by_filename = [{p["filename"]: p for p in preds} for preds in test_pred_lists]
    filenames = sorted(by_filename[0].keys())
    if not all(set(d.keys()) == set(filenames) for d in by_filename):
        return None

    ens_confs, ens_ious = [], []
    for fname in filenames:
        per_seed = [d[fname] for d in by_filename]
        confs = [p["confidence"] for p in per_seed]
        ious = [p["iou"] for p in per_seed]
        ens_confs.append(float(np.mean(confs)))
        best_idx = int(np.argmax(confs))
        ens_ious.append(ious[best_idx])  # confidence-weighted box selection, see docstring

    ens_confs = np.array(ens_confs)
    ens_ious = np.array(ens_ious)
    return {
        "n_test": n,
        "ensemble_auroc": M.error_detection_auroc(ens_confs, ens_ious),
        "ensemble_ece": M.detection_aware_ece(ens_confs, ens_ious)[0],
        "ensemble_brier": M.brier_score(ens_confs, ens_ious),
    }


def main():
    cells = load_all_results()
    n_with_innerval = sum(1 for c in cells.values() if c["inner_val"] is not None)
    print(f"Loaded {len(cells)} result cells, {n_with_innerval} with inner_val recovered")

    per_run_rows = []
    for key, cell in sorted(cells.items()):
        dataset, held_out, seed, lam, arch = key
        methods = per_run_methods(cell)
        per_run_rows.append({"dataset": dataset, "held_out_sequence": held_out, "seed": seed,
                               "label_smoothing_lambda": lam, "arch": arch, **methods})

    seeds_all = sorted({k[2] for k in cells})
    ensemble_rows = []
    seen_ensemble_keys = set()
    for (dataset, held_out, seed, lam, arch) in cells:
        ekey = (dataset, held_out, lam, arch)
        if ekey in seen_ensemble_keys:
            continue
        seen_ensemble_keys.add(ekey)
        em = ensemble_methods(cells, dataset, held_out, lam, arch, seeds_all)
        if em is not None:
            ensemble_rows.append({"dataset": dataset, "held_out_sequence": held_out,
                                    "label_smoothing_lambda": lam, "arch": arch, **em})

    out = {"per_run": per_run_rows, "ensemble": ensemble_rows}
    out_path = os.path.join(RESULTS_DIR, "uncertainty_analysis.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}: {len(per_run_rows)} per-run rows, {len(ensemble_rows)} ensemble rows")

    # summary: mean +/- std across seeds, grouped by dataset x held_out x lambda x arch
    groups = defaultdict(list)
    for r in per_run_rows:
        gkey = (r["dataset"], r["held_out_sequence"], r["label_smoothing_lambda"], r["arch"])
        groups[gkey].append(r)

    summary_path = os.path.join(RESULTS_DIR, "uncertainty_analysis_summary.csv")
    fields = ["dataset", "held_out_sequence", "label_smoothing_lambda", "arch", "n_seeds",
              "native_auroc_mean", "native_auroc_std", "native_ece_mean", "native_ece_std",
              "native_brier_mean", "native_brier_std",
              "temp_ece_mean", "temp_ece_std", "temp_brier_mean", "temp_brier_std",
              "conformal_coverage_mean", "conformal_coverage_std",
              "ensemble_auroc", "ensemble_ece", "ensemble_brier"]
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for gkey, rows in sorted(groups.items()):
            dataset, held_out, lam, arch = gkey
            def mean_std(field):
                vals = [r[field] for r in rows if r.get(field) is not None]
                if not vals:
                    return None, None
                return float(np.mean(vals)), float(np.std(vals))
            na_m, na_s = mean_std("native_auroc")
            ne_m, ne_s = mean_std("native_ece")
            nb_m, nb_s = mean_std("native_brier")
            te_m, te_s = mean_std("temp_ece")
            tb_m, tb_s = mean_std("temp_brier")
            cc_m, cc_s = mean_std("conformal_coverage")
            ens = next((e for e in ensemble_rows if (e["dataset"], e["held_out_sequence"],
                         e["label_smoothing_lambda"], e["arch"]) == gkey), None)
            w.writerow([dataset, held_out, lam, arch, len(rows),
                         na_m, na_s, ne_m, ne_s, nb_m, nb_s, te_m, te_s, tb_m, tb_s, cc_m, cc_s,
                         ens["ensemble_auroc"] if ens else None,
                         ens["ensemble_ece"] if ens else None,
                         ens["ensemble_brier"] if ens else None])
    print(f"Wrote {summary_path}: {len(groups)} groups")


if __name__ == "__main__":
    main()
