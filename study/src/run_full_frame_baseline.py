"""Two trivial, non-learned baselines against the *actual* merged ground-truth boxes
already in data/labels and data_endovis/labels -- pure geometry, no model, no inference,
computed once per dataset:

(a) IoU of a constant full-frame box (the entire image) against every image's merged GT box,
    and the fraction of images where that IoU >= 0.5.
(b) IoU of the dataset's own mean GT box (the average of the normalized GT boxes in that
    dataset) against every image's merged GT box, and the fraction >= 0.5.

These establish a floor: how much of a trained model's apparent IoU performance could be
matched by a box that ignores the image entirely. The related question of how often a
model's own predictions are near-full-frame, and whether predicted box area alone carries
error-detection signal, requires actual predicted box coordinates, which are not persisted
in any existing result file -- those are computed in run_instrument_sensitivity_analysis.py
from the Kaggle re-inference pass.

Output: study/results/full_frame_baseline.json
"""
import os
import csv
import json

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
RESULTS_DIR = os.path.join(HERE, "results")

DATASETS = {
    "opencas": (os.path.join(HERE, "data", "manifest.csv"), os.path.join(HERE, "data", "labels")),
    "endovis": (os.path.join(HERE, "data_endovis", "manifest.csv"), os.path.join(HERE, "data_endovis", "labels")),
}


def load_gt_norm(label_path):
    """Returns (xc, yc, w, h) in normalized [0,1] coords, and the xyxy normalized box."""
    with open(label_path) as f:
        _, xc, yc, bw, bh = map(float, f.readline().split())
    x1, y1 = xc - bw / 2, yc - bh / 2
    x2, y2 = xc + bw / 2, yc + bh / 2
    return (xc, yc, bw, bh), (x1, y1, x2, y2)


def iou_xyxy(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def main():
    report = {}
    for dataset, (manifest_path, labels_dir) in DATASETS.items():
        manifest = list(csv.DictReader(open(manifest_path)))
        norm_boxes = []
        xyxy_boxes = []
        for row in manifest:
            lbl_path = os.path.join(labels_dir, row["sequence"], row["filename"].rsplit(".", 1)[0] + ".txt")
            if not os.path.exists(lbl_path):
                continue
            norm, xyxy = load_gt_norm(lbl_path)
            norm_boxes.append(norm)
            xyxy_boxes.append(xyxy)

        n = len(xyxy_boxes)
        full_frame_box = (0.0, 0.0, 1.0, 1.0)

        # (a) constant full-frame box vs every GT box
        full_frame_ious = [iou_xyxy(full_frame_box, b) for b in xyxy_boxes]
        full_frame_hit_rate = sum(1 for v in full_frame_ious if v >= 0.5) / n

        # (b) dataset's own mean GT box (mean of normalized xc,yc,w,h) vs every GT box
        mean_xc = sum(b[0] for b in norm_boxes) / n
        mean_yc = sum(b[1] for b in norm_boxes) / n
        mean_w = sum(b[2] for b in norm_boxes) / n
        mean_h = sum(b[3] for b in norm_boxes) / n
        mean_box_xyxy = (mean_xc - mean_w / 2, mean_yc - mean_h / 2, mean_xc + mean_w / 2, mean_yc + mean_h / 2)
        mean_box_ious = [iou_xyxy(mean_box_xyxy, b) for b in xyxy_boxes]
        mean_box_hit_rate = sum(1 for v in mean_box_ious if v >= 0.5) / n

        report[dataset] = {
            "n_images": n,
            "mean_gt_box_normalized_xcycwh": [mean_xc, mean_yc, mean_w, mean_h],
            "full_frame_box_vs_gt": {
                "mean_iou": sum(full_frame_ious) / n,
                "frac_iou_ge_0.5": full_frame_hit_rate,
            },
            "mean_gt_box_vs_gt": {
                "mean_iou": sum(mean_box_ious) / n,
                "frac_iou_ge_0.5": mean_box_hit_rate,
            },
        }
        print(f"{dataset}: n={n}, full-frame-box hit-rate(IoU>=0.5)={full_frame_hit_rate:.4f}, "
              f"mean-GT-box hit-rate(IoU>=0.5)={mean_box_hit_rate:.4f}")

    out_path = os.path.join(RESULTS_DIR, "full_frame_baseline.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
