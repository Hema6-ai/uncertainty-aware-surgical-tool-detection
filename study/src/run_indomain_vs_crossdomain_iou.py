"""Resubmission revision item 3(c): the Discussion claims raw detection (IoU) degrades less
under cross-dataset shift than confidence's reliability (AUROC) does. The existing
cross_dataset_analysis.json already has in_domain_auroc/cross_domain_auroc but only a bare
cross_domain_mean_iou (no in-domain IoU to compare it against) -- not an actual in-domain vs.
cross-domain comparison. This computes the missing in-domain mean IoU per cell (mean of the
"iou" field already in that cell's own test_predictions, from its own held-out test set) and
joins it to cross_dataset_analysis.json, then reports the relative degradation of each metric
so the claim can be verified or dropped, not just asserted.

Output: study/results/indomain_vs_crossdomain_iou.json,
study/results/indomain_vs_crossdomain_iou_summary.csv
"""
import os
import csv
import json
import glob

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
RESULTS_DIR = os.path.join(HERE, "results")


def main():
    native_cells = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json")):
        d = json.load(open(path))
        if "test_predictions" not in d or "label_smoothing_lambda" not in d:
            continue
        key = (d["dataset"], d["held_out_sequence"], d["seed"], d["label_smoothing_lambda"], d["arch"])
        ious = [p["iou"] for p in d["test_predictions"]]
        native_cells[key] = float(np.mean(ious)) if ious else None

    cross_rows = json.load(open(os.path.join(RESULTS_DIR, "cross_dataset_analysis.json")))["per_run"]

    joined = []
    for r in cross_rows:
        key = (r["dataset"], r["held_out_sequence"], r["seed"], r["label_smoothing_lambda"], r["arch"])
        in_domain_mean_iou = native_cells.get(key)
        if in_domain_mean_iou is None:
            continue
        cross_mean_iou = r["cross_domain_mean_iou"]
        iou_drop = in_domain_mean_iou - cross_mean_iou
        iou_rel_drop = iou_drop / in_domain_mean_iou if in_domain_mean_iou > 0 else None
        auroc_drop = r["auroc_drop"]
        auroc_rel_drop = auroc_drop / r["in_domain_auroc"] if r["in_domain_auroc"] > 0 else None
        joined.append({
            **r, "in_domain_mean_iou": in_domain_mean_iou, "cross_domain_mean_iou": cross_mean_iou,
            "iou_abs_drop": iou_drop, "iou_rel_drop": iou_rel_drop,
            "auroc_rel_drop": auroc_rel_drop,
        })

    out_json = os.path.join(RESULTS_DIR, "indomain_vs_crossdomain_iou.json")
    json.dump(joined, open(out_json, "w"), indent=2)

    by_combo = {}
    for r in joined:
        key = (r["dataset"], r["arch"])
        by_combo.setdefault(key, []).append(r)

    summary_path = os.path.join(RESULTS_DIR, "indomain_vs_crossdomain_iou_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "arch", "n", "mean_in_domain_iou", "mean_cross_domain_iou",
                     "mean_iou_rel_drop", "mean_in_domain_auroc", "mean_cross_domain_auroc",
                     "mean_auroc_rel_drop"])
        for (dataset, arch), rows in sorted(by_combo.items()):
            w.writerow([
                dataset, arch, len(rows),
                f"{np.mean([r['in_domain_mean_iou'] for r in rows]):.4f}",
                f"{np.mean([r['cross_domain_mean_iou'] for r in rows]):.4f}",
                f"{np.mean([r['iou_rel_drop'] for r in rows]):.4f}",
                f"{np.mean([r['in_domain_auroc'] for r in rows]):.4f}",
                f"{np.mean([r['cross_domain_auroc'] for r in rows]):.4f}",
                f"{np.mean([r['auroc_rel_drop'] for r in rows]):.4f}",
            ])

    all_iou_rel = [r["iou_rel_drop"] for r in joined if r["iou_rel_drop"] is not None]
    all_auroc_rel = [r["auroc_rel_drop"] for r in joined if r["auroc_rel_drop"] is not None]
    print(f"Pooled across all {len(joined)} cells:")
    print(f"  mean relative IoU drop under cross-dataset shift:   {np.mean(all_iou_rel):.4f}")
    print(f"  mean relative AUROC drop under cross-dataset shift: {np.mean(all_auroc_rel):.4f}")
    print(f"  IoU degrades {'LESS' if np.mean(all_iou_rel) < np.mean(all_auroc_rel) else 'MORE (or equal)'} "
          f"than AUROC does, in relative terms")
    print(f"Wrote {out_json} and {summary_path}")


if __name__ == "__main__":
    main()
