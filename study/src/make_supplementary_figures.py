"""Phase 5c item 7: ensemble-size curve as a generated vector PDF figure (the 12 failure-case
photographs stay raster -- they are camera images with box overlays, not data charts, so
"vectorizing" them is not meaningful). Reads study/results/ensemble_size_curve_summary.csv
and study/results/endovis_subsample_ensemble_summary.csv directly; no numbers are hand-typed.

Output: study/manuscript/figures/ensemble_size_curve.pdf
"""
import os
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(REPO_ROOT, "manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

STYLE = {
    ("endovis", "yolov8s"): dict(color="#1b5e8f", marker="o", linestyle="-", label="EndoVis, YOLOv8s"),
    ("endovis", "yolov8m"): dict(color="#1b5e8f", marker="o", linestyle="--", label="EndoVis, YOLOv8m"),
    ("opencas", "yolov8s"): dict(color="#c0562c", marker="s", linestyle="-", label="OpenCAS, YOLOv8s"),
    ("opencas", "yolov8m"): dict(color="#c0562c", marker="s", linestyle="--", label="OpenCAS, YOLOv8m"),
}


def main():
    curve = defaultdict(dict)
    with open(os.path.join(RESULTS_DIR, "ensemble_size_curve_summary.csv")) as f:
        for row in csv.DictReader(f):
            curve[(row["dataset"], row["arch"])][int(row["M"])] = float(row["mean_auroc"])

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for key in sorted(curve):
        style = STYLE[key]
        xs = sorted(curve[key])
        ys = [curve[key][x] for x in xs]
        ax.plot(xs, ys, **style, linewidth=1.6, markersize=5)

    ax.set_xlabel("Ensemble size $M$ (number of seeds averaged)")
    ax.set_ylabel("Error-detection AUROC")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_title("Ensemble-size curve: EndoVis gains, OpenCAS does not")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False,
              borderaxespad=0.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    out_path = os.path.join(FIG_DIR, "ensemble_size_curve.pdf")
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
