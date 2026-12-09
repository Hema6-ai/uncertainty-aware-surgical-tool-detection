"""Phase 5b items A1 (cross-dataset shift), A2 (perturbations), A3 (TTA-variance) --
analysis over study/results/gapfill_yolov8{s,m}/gapfill_*.json (written by the Kaggle
gapfill-eval kernel; raw per-image confidence/IoU, no new inference here).

Abstention rate (A2) is defined relative to the SAME tau each checkpoint's own native
in-domain result already locked in on train/val (tau_selected_on_trainval in the matching
result_*.json) -- a prediction "abstains" if confidence < tau, i.e. the system would decline
to act on it. This reuses the existing tau rather than inventing a new one for perturbed
data, consistent with PREREG's "tau is chosen on train/val only" rule (perturbed/cross-
domain data is test-time-only evaluation, never involved in choosing tau).

Output:
- study/results/cross_dataset_analysis.json / _summary.csv -- in-domain vs. cross-dataset
  AUROC/ECE/Brier per checkpoint, aggregated by (dataset, arch, lambda).
- study/results/perturbation_analysis.json / _summary.csv -- AUROC drop, abstention rate,
  confident-wrong rate per (perturbation type, severity) relative to Original, aggregated by
  (dataset, arch, lambda).
- study/results/tta_analysis.json / _summary.csv -- AUROC using TTA-mean-confidence and
  using -TTA-variance-as-score, vs. native single-pass, aggregated by (dataset, arch, lambda).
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

GAPFILL_PATTERN = re.compile(r"^gapfill_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")
NATIVE_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")


def load_native_cells():
    cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json")):
        fname = os.path.basename(path)
        m = NATIVE_PATTERN.match(fname)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5))
        cells[key] = json.load(open(path))
    return cells


def load_gapfill_cells():
    cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "gapfill_yolov8*", "gapfill_*.json")):
        fname = os.path.basename(path)
        m = GAPFILL_PATTERN.match(fname)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5))
        cells[key] = json.load(open(path))
    return cells


def mean_std_csv(rows, fields, out_path, group_keys=("dataset", "arch", "label_smoothing_lambda")):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_keys)].append(r)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        header = list(group_keys) + ["n"]
        for fld in fields:
            header += [f"{fld}_mean", f"{fld}_std"]
        w.writerow(header)
        for gkey, grows in sorted(groups.items()):
            row = list(gkey) + [len(grows)]
            for fld in fields:
                vals = [r[fld] for r in grows if r.get(fld) is not None]
                row += [float(np.mean(vals)) if vals else None, float(np.std(vals)) if vals else None]
            w.writerow(row)


# ---------- A1: cross-dataset shift ----------

def analyze_cross_dataset(native_cells, gapfill_cells):
    rows = []
    for key, gf in sorted(gapfill_cells.items()):
        dataset, held_out, seed, lam, arch = key
        native = native_cells.get(key)
        if native is None:
            continue
        native_preds = native["test_predictions"]
        in_confs = np.array([p["confidence"] for p in native_preds])
        in_ious = np.array([p["iou"] for p in native_preds])
        in_auroc = M.error_detection_auroc(in_confs, in_ious)
        in_ece = M.detection_aware_ece(in_confs, in_ious)[0]

        cross_preds = gf["cross_dataset"]["per_image"]
        cx_confs = np.array([p["confidence"] for p in cross_preds])
        cx_ious = np.array([p["iou"] for p in cross_preds])
        cx_auroc = M.error_detection_auroc(cx_confs, cx_ious)
        cx_ece = M.detection_aware_ece(cx_confs, cx_ious)[0]
        cx_brier = M.brier_score(cx_confs, cx_ious)
        cx_mean_iou = float(np.mean(cx_ious))

        rows.append({
            "dataset": dataset, "held_out_sequence": held_out, "seed": seed,
            "label_smoothing_lambda": lam, "arch": arch,
            "other_dataset": gf["cross_dataset"]["other_dataset"],
            "in_domain_auroc": in_auroc, "cross_domain_auroc": cx_auroc,
            "auroc_drop": (in_auroc - cx_auroc) if (in_auroc is not None and cx_auroc is not None) else None,
            "in_domain_ece": in_ece, "cross_domain_ece": cx_ece, "cross_domain_brier": cx_brier,
            "cross_domain_mean_iou": cx_mean_iou, "n_cross_images": len(cross_preds),
        })
    return rows


# ---------- A2: perturbations ----------

def analyze_perturbations(native_cells, gapfill_cells):
    rows = []
    for key, gf in sorted(gapfill_cells.items()):
        dataset, held_out, seed, lam, arch = key
        native = native_cells.get(key)
        if native is None:
            continue
        tau = native.get("tau_selected_on_trainval")
        native_preds = native["test_predictions"]
        orig_confs = np.array([p["confidence"] for p in native_preds])
        orig_ious = np.array([p["iou"] for p in native_preds])
        orig_auroc = M.error_detection_auroc(orig_confs, orig_ious)
        orig_abstention = float(np.mean(orig_confs < tau)) if tau is not None else None
        orig_cwr, _ = M.confident_wrong_rate(orig_confs, orig_ious, tau) if tau is not None else (None, None)

        for pert_name, by_sev in gf["perturbations"].items():
            for sev, preds in by_sev.items():
                confs = np.array([p["confidence"] for p in preds])
                ious = np.array([p["iou"] for p in preds])
                auroc = M.error_detection_auroc(confs, ious)
                abstention = float(np.mean(confs < tau)) if tau is not None else None
                cwr, _ = M.confident_wrong_rate(confs, ious, tau) if tau is not None else (None, None)
                rows.append({
                    "dataset": dataset, "held_out_sequence": held_out, "seed": seed,
                    "label_smoothing_lambda": lam, "arch": arch,
                    "perturbation": pert_name, "severity": int(sev),
                    "original_auroc": orig_auroc, "perturbed_auroc": auroc,
                    "auroc_drop": (orig_auroc - auroc) if (orig_auroc is not None and auroc is not None) else None,
                    "original_abstention_rate": orig_abstention, "perturbed_abstention_rate": abstention,
                    "abstention_rate_increase": (abstention - orig_abstention) if (abstention is not None and orig_abstention is not None) else None,
                    "original_confident_wrong_rate": orig_cwr, "perturbed_confident_wrong_rate": cwr,
                    "confident_wrong_rate_increase": (cwr - orig_cwr) if (cwr is not None and orig_cwr is not None) else None,
                })
    return rows


# ---------- A3: TTA-variance ----------

def analyze_tta(native_cells, gapfill_cells):
    rows = []
    for key, gf in sorted(gapfill_cells.items()):
        dataset, held_out, seed, lam, arch = key
        native = native_cells.get(key)
        if native is None:
            continue
        native_preds = native["test_predictions"]
        native_confs = np.array([p["confidence"] for p in native_preds])
        native_ious = np.array([p["iou"] for p in native_preds])
        native_auroc = M.error_detection_auroc(native_confs, native_ious)

        tta_preds = gf["tta"]
        tta_mean_confs = np.array([p["tta_mean_confidence"] for p in tta_preds])
        tta_variances = np.array([p["tta_variance"] for p in tta_preds])
        tta_ious = np.array([p["original_iou"] for p in tta_preds])

        tta_mean_auroc = M.error_detection_auroc(tta_mean_confs, tta_ious)
        tta_neg_var_auroc = M.error_detection_auroc(-tta_variances, tta_ious)

        rows.append({
            "dataset": dataset, "held_out_sequence": held_out, "seed": seed,
            "label_smoothing_lambda": lam, "arch": arch,
            "native_auroc": native_auroc,
            "tta_mean_conf_auroc": tta_mean_auroc,
            "tta_neg_variance_auroc": tta_neg_var_auroc,
            "tta_mean_conf_minus_native": (tta_mean_auroc - native_auroc) if (tta_mean_auroc is not None and native_auroc is not None) else None,
            "mean_tta_variance": float(np.mean(tta_variances)),
        })
    return rows


def main():
    native_cells = load_native_cells()
    gapfill_cells = load_gapfill_cells()
    print(f"Loaded {len(native_cells)} native cells, {len(gapfill_cells)} gapfill cells")

    # --- A1 ---
    cross_rows = analyze_cross_dataset(native_cells, gapfill_cells)
    json.dump({"per_run": cross_rows}, open(os.path.join(RESULTS_DIR, "cross_dataset_analysis.json"), "w"), indent=2)
    mean_std_csv(cross_rows, ["in_domain_auroc", "cross_domain_auroc", "auroc_drop",
                                "in_domain_ece", "cross_domain_ece", "cross_domain_brier"],
                 os.path.join(RESULTS_DIR, "cross_dataset_analysis_summary.csv"))
    print(f"A1 cross-dataset: {len(cross_rows)} rows")

    # --- A2 ---
    pert_rows = analyze_perturbations(native_cells, gapfill_cells)
    json.dump({"per_run": pert_rows}, open(os.path.join(RESULTS_DIR, "perturbation_analysis.json"), "w"), indent=2)
    mean_std_csv(pert_rows, ["auroc_drop", "abstention_rate_increase", "confident_wrong_rate_increase",
                              "perturbed_auroc", "perturbed_abstention_rate", "perturbed_confident_wrong_rate"],
                 os.path.join(RESULTS_DIR, "perturbation_analysis_summary.csv"),
                 group_keys=("dataset", "arch", "perturbation", "severity"))
    print(f"A2 perturbations: {len(pert_rows)} rows")

    # --- A3 ---
    tta_rows = analyze_tta(native_cells, gapfill_cells)
    json.dump({"per_run": tta_rows}, open(os.path.join(RESULTS_DIR, "tta_analysis.json"), "w"), indent=2)
    mean_std_csv(tta_rows, ["native_auroc", "tta_mean_conf_auroc", "tta_neg_variance_auroc",
                              "tta_mean_conf_minus_native", "mean_tta_variance"],
                 os.path.join(RESULTS_DIR, "tta_analysis_summary.csv"))
    print(f"A3 TTA: {len(tta_rows)} rows")

    # Quick printed sanity summary
    print("\n--- A1 cross-dataset AUROC drop (mean across all cells) ---")
    drops = [r["auroc_drop"] for r in cross_rows if r["auroc_drop"] is not None]
    print(f"mean drop (in-domain - cross-domain) = {np.mean(drops):.4f}  (n={len(drops)})")

    print("\n--- A2 perturbation AUROC drop by type (mean across all severities/cells) ---")
    by_pert = defaultdict(list)
    for r in pert_rows:
        if r["auroc_drop"] is not None:
            by_pert[r["perturbation"]].append(r["auroc_drop"])
    for name, vals in sorted(by_pert.items()):
        print(f"  {name}: mean drop = {np.mean(vals):.4f}  (n={len(vals)})")

    print("\n--- A3 TTA mean-confidence AUROC vs. native (mean diff) ---")
    diffs = [r["tta_mean_conf_minus_native"] for r in tta_rows if r["tta_mean_conf_minus_native"] is not None]
    print(f"mean diff = {np.mean(diffs):.4f}  (n={len(diffs)})")
    nv_aurocs = [r["tta_neg_variance_auroc"] for r in tta_rows if r["tta_neg_variance_auroc"] is not None]
    print(f"TTA -variance-as-score mean AUROC = {np.mean(nv_aurocs):.4f}  (chance=0.5)")


if __name__ == "__main__":
    main()
