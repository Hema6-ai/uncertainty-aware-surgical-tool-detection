"""Phase 5b item A4/A5: mAP50/50-95, selective risk at {0.9,0.8,0.7,0.5,0.3} coverage, AURC,
precision/recall at the already-chosen tau, and the ensemble-size curve M=1..5 --inference
AUROC vs. the number of ensembled seeds.

Everything here is read-only over study/results/*/result_*.json's already-stored
test_predictions (raw per-image confidence/IoU pairs) -- no new inference, no checkpoints
touched. mAP/selective-risk/AURC/precision-recall were never written to a dedicated report
before this (they existed only inside each individual result JSON's "metrics" field); this
script aggregates them across the grid the same way run_uncertainty_analysis.py aggregates
AUROC/ECE/Brier.

Output: study/results/additional_metrics.json (per-run) and
study/results/additional_metrics_summary.csv (mean +/- std across seeds, per dataset x
held_out x lambda x arch) plus study/results/ensemble_size_curve.{json,csv}.
"""
import os
import sys
import json
import glob
import csv
import re
from collections import defaultdict
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

RESULT_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")
COVERAGES = [0.9, 0.8, 0.7, 0.5, 0.3]


def load_all_cells():
    cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json")):
        fname = os.path.basename(path)
        m = RESULT_PATTERN.match(fname)
        if not m:
            continue
        dataset, held_out, seed, lam, arch = m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5)
        cells[(dataset, held_out, seed, lam, arch)] = json.load(open(path))
    return cells


def per_run_metrics(result):
    preds = result["test_predictions"]
    confs = np.array([p["confidence"] for p in preds])
    ious = np.array([p["iou"] for p in preds])
    tau = result.get("tau_selected_on_trainval")

    map50 = M.average_precision_at_iou(confs, ious, iou_thresh=0.5)
    map5095, n_valid_thresh = M.map_50_95(confs, ious)
    _, _, aurc = M.risk_coverage_curve(confs, ious)
    sel_risk = {str(c): M.selective_risk_at_coverage(confs, ious, c) for c in COVERAGES}
    precision, recall, n_accepted = M.precision_recall_at_tau(confs, ious, tau) if tau is not None else (None, None, None)

    out = {
        "n_test": len(preds),
        "tau": tau,
        "map50": map50,
        "map50_95": map5095,
        "map50_95_n_valid_thresholds": n_valid_thresh,
        "aurc": aurc,
        "precision_at_tau": precision,
        "recall_at_tau": recall,
        "n_accepted_at_tau": n_accepted,
    }
    for c in COVERAGES:
        out[f"selective_risk_at_{c}"] = sel_risk[str(c)]
    return out


def ensemble_size_curve(cells, dataset, held_out, lam, arch, seeds):
    """AUROC vs. number of ensembled seeds M=1..5. For M=1, 'ensemble' is just each single
    seed's own native AUROC (mean across the 5 choices of which seed). For M=2..5, average
    over all C(5,M) subsets of the available seeds, same confidence-weighted-box-selection
    ensembling rule as run_uncertainty_analysis.py's ensemble_methods."""
    runs = {s: cells.get((dataset, held_out, s, lam, arch)) for s in seeds}
    if any(v is None for v in runs.values()):
        return None
    pred_lists = {s: {p["filename"]: p for p in runs[s]["test_predictions"]} for s in seeds}
    filenames = sorted(pred_lists[seeds[0]].keys())
    if not all(set(pred_lists[s].keys()) == set(filenames) for s in seeds):
        return None

    curve = {}
    for m_size in range(1, len(seeds) + 1):
        subset_aurocs = []
        for subset in combinations(seeds, m_size):
            ens_confs, ens_ious = [], []
            for fname in filenames:
                per_seed = [pred_lists[s][fname] for s in subset]
                confs = [p["confidence"] for p in per_seed]
                ious = [p["iou"] for p in per_seed]
                ens_confs.append(float(np.mean(confs)))
                ens_ious.append(ious[int(np.argmax(confs))])
            auroc = M.error_detection_auroc(np.array(ens_confs), np.array(ens_ious))
            if auroc is not None:
                subset_aurocs.append(auroc)
        curve[m_size] = {
            "mean_auroc": float(np.mean(subset_aurocs)) if subset_aurocs else None,
            "n_subsets": len(subset_aurocs),
            "n_subsets_possible": len(list(combinations(seeds, m_size))),
        }
    return curve


def main():
    cells = load_all_cells()
    print(f"Loaded {len(cells)} result cells")

    per_run_rows = []
    for key, result in sorted(cells.items()):
        dataset, held_out, seed, lam, arch = key
        metrics_row = per_run_metrics(result)
        per_run_rows.append({"dataset": dataset, "held_out_sequence": held_out, "seed": seed,
                               "label_smoothing_lambda": lam, "arch": arch, **metrics_row})

    out_path = os.path.join(RESULTS_DIR, "additional_metrics.json")
    with open(out_path, "w") as f:
        json.dump({"per_run": per_run_rows}, f, indent=2)
    print(f"Wrote {out_path}: {len(per_run_rows)} rows")

    groups = defaultdict(list)
    for r in per_run_rows:
        groups[(r["dataset"], r["held_out_sequence"], r["label_smoothing_lambda"], r["arch"])].append(r)

    summary_path = os.path.join(RESULTS_DIR, "additional_metrics_summary.csv")
    fields = ["dataset", "held_out_sequence", "label_smoothing_lambda", "arch", "n_seeds",
              "map50_mean", "map50_std", "map50_95_mean", "map50_95_std",
              "aurc_mean", "aurc_std",
              "selective_risk_at_0.9_mean", "selective_risk_at_0.8_mean",
              "selective_risk_at_0.7_mean", "selective_risk_at_0.5_mean",
              "selective_risk_at_0.3_mean",
              "precision_at_tau_mean", "recall_at_tau_mean"]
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
            m50_m, m50_s = mean_std("map50")
            m95_m, m95_s = mean_std("map50_95")
            au_m, au_s = mean_std("aurc")
            p_m, _ = mean_std("precision_at_tau")
            r_m, _ = mean_std("recall_at_tau")
            row = [dataset, held_out, lam, arch, len(rows), m50_m, m50_s, m95_m, m95_s, au_m, au_s]
            for c in [0.9, 0.8, 0.7, 0.5, 0.3]:
                m, _ = mean_std(f"selective_risk_at_{c}")
                row.append(m)
            row += [p_m, r_m]
            w.writerow(row)
    print(f"Wrote {summary_path}: {len(groups)} groups")

    # Ensemble-size curve, per dataset x arch (pooled across held_out x lambda like the
    # existing ensemble analysis groups)
    seeds_all = sorted({k[2] for k in cells})
    curves = []
    seen = set()
    for (dataset, held_out, seed, lam, arch) in cells:
        ekey = (dataset, held_out, lam, arch)
        if ekey in seen:
            continue
        seen.add(ekey)
        curve = ensemble_size_curve(cells, dataset, held_out, lam, arch, seeds_all)
        if curve is not None:
            curves.append({"dataset": dataset, "held_out_sequence": held_out,
                             "label_smoothing_lambda": lam, "arch": arch, "curve": curve})

    curve_path = os.path.join(RESULTS_DIR, "ensemble_size_curve.json")
    with open(curve_path, "w") as f:
        json.dump(curves, f, indent=2)
    print(f"Wrote {curve_path}: {len(curves)} groups")

    # Pooled summary: mean AUROC at each M, across all (dataset, arch) groups
    pooled_csv = os.path.join(RESULTS_DIR, "ensemble_size_curve_summary.csv")
    pooled = defaultdict(lambda: defaultdict(list))
    for c in curves:
        for m_size, v in c["curve"].items():
            if v["mean_auroc"] is not None:
                pooled[(c["dataset"], c["arch"])][m_size].append(v["mean_auroc"])
    with open(pooled_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "arch", "M", "mean_auroc", "n_groups"])
        for (dataset, arch), by_m in sorted(pooled.items()):
            for m_size in sorted(by_m):
                vals = by_m[m_size]
                w.writerow([dataset, arch, m_size, float(np.mean(vals)), len(vals)])
    print(f"Wrote {pooled_csv}")


if __name__ == "__main__":
    main()
