"""Phase 5c item 3 (second part): tests the test-set-size hypothesis for the ensembling
effect directly, rather than stating it as an unverified causal claim. EndoVis held-out test
sets are 69-75 images; OpenCAS's are exactly 40 every fold. This script subsamples each
EndoVis held-out sequence's test set down to 40 images (matching OpenCAS exactly) and
recomputes the ensemble-size curve (M=1..5) on the subsample, repeated over many random
subsamples per sequence to get a stable estimate (not just one arbitrary subsample draw).

This is read-only over already-stored per-image test_predictions -- no new inference.

Output: study/results/endovis_subsample_ensemble.json (per-sequence, per-subsample-draw
curves) and study/results/endovis_subsample_ensemble_summary.csv (mean AUROC at each M,
full-size EndoVis vs. subsampled-to-40 EndoVis vs. OpenCAS, per architecture).
"""
import os
import sys
import json
import glob
import re
import csv
from collections import defaultdict
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
RESULT_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")

TARGET_N = 40  # OpenCAS's exact per-fold test-set size, every held-out sequence
N_SUBSAMPLE_DRAWS = 200
RNG_SEED = 20261204


def load_cells():
    cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json")):
        fname = os.path.basename(path)
        m = RESULT_PATTERN.match(fname)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5))
        cells[key] = json.load(open(path))
    return cells


def ensemble_auroc_for_subset(cells, dataset, held_out, lam, arch, seeds, filenames):
    """Same confidence-weighted-box-selection ensembling rule as elsewhere in this study,
    restricted to the given subset of filenames."""
    runs = {s: cells.get((dataset, held_out, s, lam, arch)) for s in seeds}
    if any(v is None for v in runs.values()):
        return None
    pred_lists = {s: {p["filename"]: p for p in runs[s]["test_predictions"]} for s in seeds}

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
        curve[m_size] = float(np.mean(subset_aurocs)) if subset_aurocs else None
    return curve


def main():
    cells = load_cells()
    seeds_all = sorted({k[2] for k in cells})
    rng = np.random.RandomState(RNG_SEED)

    # Identify EndoVis (held_out, lam, arch) groups and their full filename list
    endovis_groups = defaultdict(set)
    for (dataset, held_out, seed, lam, arch), result in cells.items():
        if dataset != "endovis":
            continue
        for p in result["test_predictions"]:
            endovis_groups[(held_out, lam, arch)].add(p["filename"])

    per_group_results = []
    for (held_out, lam, arch), filenames in sorted(endovis_groups.items()):
        filenames = sorted(filenames)
        n_full = len(filenames)
        if n_full < TARGET_N:
            print(f"SKIP {held_out} {lam} {arch}: only {n_full} images, below target {TARGET_N}")
            continue

        full_curve = ensemble_auroc_for_subset(cells, "endovis", held_out, lam, arch, seeds_all, filenames)

        subsample_curves = defaultdict(list)
        for draw in range(N_SUBSAMPLE_DRAWS):
            subset = rng.choice(filenames, size=TARGET_N, replace=False)
            curve = ensemble_auroc_for_subset(cells, "endovis", held_out, lam, arch, seeds_all, subset)
            if curve is None:
                continue
            for m_size, auroc in curve.items():
                if auroc is not None:
                    subsample_curves[m_size].append(auroc)

        per_group_results.append({
            "held_out_sequence": held_out, "label_smoothing_lambda": lam, "arch": arch,
            "n_full": n_full, "n_subsampled": TARGET_N, "n_draws": N_SUBSAMPLE_DRAWS,
            "full_size_curve": full_curve,
            "subsampled_curve_mean": {m: float(np.mean(v)) if v else None for m, v in subsample_curves.items()},
            "subsampled_curve_std": {m: float(np.std(v)) if v else None for m, v in subsample_curves.items()},
        })

    out_path = os.path.join(RESULTS_DIR, "endovis_subsample_ensemble.json")
    with open(out_path, "w") as f:
        json.dump(per_group_results, f, indent=2)
    print(f"Wrote {out_path}: {len(per_group_results)} groups")

    # Pooled summary, per arch: full-size EndoVis vs. subsampled-to-40 EndoVis vs. OpenCAS
    opencas_curve_path = os.path.join(RESULTS_DIR, "ensemble_size_curve_summary.csv")
    opencas_rows = list(csv.DictReader(open(opencas_curve_path)))

    summary_path = os.path.join(RESULTS_DIR, "endovis_subsample_ensemble_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "M", "endovis_full_mean", "endovis_subsampled_to_40_mean",
                     "opencas_native_mean"])
        for arch in sorted({r["arch"] for r in per_group_results}):
            garch = [r for r in per_group_results if r["arch"] == arch]
            for m_size in range(1, 6):
                full_vals = [r["full_size_curve"].get(str(m_size), r["full_size_curve"].get(m_size))
                             for r in garch if r["full_size_curve"]]
                full_vals = [v for v in full_vals if v is not None]
                sub_vals = [r["subsampled_curve_mean"].get(str(m_size), r["subsampled_curve_mean"].get(m_size))
                            for r in garch if r["subsampled_curve_mean"]]
                sub_vals = [v for v in sub_vals if v is not None]
                opencas_val = next((float(row["mean_auroc"]) for row in opencas_rows
                                      if row["dataset"] == "opencas" and row["arch"] == arch
                                      and int(row["M"]) == m_size), None)
                w.writerow([arch, m_size,
                             float(np.mean(full_vals)) if full_vals else None,
                             float(np.mean(sub_vals)) if sub_vals else None,
                             opencas_val])
    print(f"Wrote {summary_path}")

    for arch in sorted({r["arch"] for r in per_group_results}):
        garch = [r for r in per_group_results if r["arch"] == arch]
        m1 = [r["full_size_curve"].get("1", r["full_size_curve"].get(1)) for r in garch if r["full_size_curve"]]
        m5 = [r["full_size_curve"].get("5", r["full_size_curve"].get(5)) for r in garch if r["full_size_curve"]]
        m1s = [r["subsampled_curve_mean"].get("1", r["subsampled_curve_mean"].get(1)) for r in garch if r["subsampled_curve_mean"]]
        m5s = [r["subsampled_curve_mean"].get("5", r["subsampled_curve_mean"].get(5)) for r in garch if r["subsampled_curve_mean"]]
        m1 = [v for v in m1 if v is not None]; m5 = [v for v in m5 if v is not None]
        m1s = [v for v in m1s if v is not None]; m5s = [v for v in m5s if v is not None]
        print(f"\n{arch}: full-size EndoVis M=1->M=5 gain = {np.mean(m5)-np.mean(m1):.4f}; "
              f"subsampled-to-40 EndoVis M=1->M=5 gain = {np.mean(m5s)-np.mean(m1s):.4f}")


if __name__ == "__main__":
    main()
