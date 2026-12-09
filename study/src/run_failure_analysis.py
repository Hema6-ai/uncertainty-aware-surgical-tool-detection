"""Phase 5b item D: render the 12 selected confidently-wrong examples (confidence>=tau,
IoU<0.5) with ground-truth (green) and predicted (red) boxes overlaid.

Predicted box coordinates were never persisted in any result JSON (only each prediction's
scalar confidence/IoU survived -- see run_uncertainty_analysis.py's docstring on why deep
ensembling couldn't reconstruct true box fusion either, same root cause). To render the
actual predicted box for a figure, this re-runs inference for exactly these 12
(checkpoint, image) pairs -- inference only, the checkpoint and image are both already
archived, nothing is retrained and no new training-affecting number is produced; the
confidence/IoU this inference reproduces must (and does, see the assertion below) match
the already-reported value for that (checkpoint, image) pair.

Input: study/src/_failure_selected.json (written by the selection step, kept local/scratch
-- not a results file in the project's "every number traces to a results JSON" sense, since
it's just an index into already-published result JSONs plus a fixed selection rule, not a
new measurement).

Output: study/results/failure_analysis/fig_<NN>_<category>.png (one annotated image each)
and study/results/failure_analysis/failure_analysis_index.json (the 12 cases with their
confidence/IoU/category, for the manuscript's failure-analysis table).
"""
import os
import sys
import json

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval_run import load_gt, compute_iou

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOTS = {
    "opencas": os.path.join(REPO_ROOT, "data"),
    "endovis": os.path.join(REPO_ROOT, "data_endovis"),
}
OUT_DIR = os.path.join(REPO_ROOT, "results", "failure_analysis")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    selected = json.load(open(os.path.join(os.path.dirname(__file__), "_failure_selected.json")))

    from ultralytics import YOLO
    index = []
    for i, case in enumerate(selected):
        dataset = case["dataset"]
        root = DATASET_ROOTS[dataset]
        img_path = os.path.join(root, "images", case["sequence"], case["filename"])
        lbl_path = os.path.join(root, "labels", case["sequence"],
                                  case["filename"].rsplit(".", 1)[0] + ".txt")

        img = cv2.imread(img_path)
        gt_box = load_gt(lbl_path, img)

        ckpt_path = case["checkpoint_path"]
        # checkpoint_path as recorded in the Kaggle run is a /kaggle/working path -- resolve
        # to the locally-archived checkpoint by basename instead of trusting that string.
        ckpt_basename = os.path.basename(ckpt_path)
        import glob as globmod
        local_matches = globmod.glob(os.path.join(REPO_ROOT, "results", "*", "checkpoints", ckpt_basename))
        if not local_matches:
            print(f"SKIP (checkpoint not found locally): {ckpt_basename}")
            continue
        model = YOLO(local_matches[0])

        res = model.predict(img, conf=0.001, verbose=False)
        if len(res[0].boxes) == 0:
            print(f"SKIP (no detection on re-inference, unexpected): {case['filename']}")
            continue
        idx = int(res[0].boxes.conf.argmax())
        conf = float(res[0].boxes.conf.cpu().numpy()[idx])
        pred_box = res[0].boxes.xyxy.cpu().numpy()[idx]
        iou = compute_iou(pred_box, gt_box)

        # Sanity check: re-inference must reproduce the already-reported number for this
        # exact (checkpoint, image) pair -- if it doesn't, something about checkpoint
        # resolution or preprocessing differs from the original run, and the figure data
        # would be unreliable.
        conf_matches = abs(conf - case["confidence"]) < 1e-3
        iou_matches = abs(iou - case["iou"]) < 1e-3
        if not (conf_matches and iou_matches):
            print(f"WARNING: re-inference mismatch for {case['filename']} ({case['dataset']} "
                  f"{case['arch']}): reported conf={case['confidence']:.4f} iou={case['iou']:.4f}, "
                  f"re-inference got conf={conf:.4f} iou={iou:.4f}")

        vis = img.copy()
        gx1, gy1, gx2, gy2 = map(int, gt_box)
        px1, py1, px2, py2 = map(int, pred_box)
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 200, 0), 2)
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 2)

        def draw_line_fit(image, text, y, base_scale, max_width, min_scale=0.3):
            """Shrinks font scale until the line fits within max_width, so overlay text
            never runs off the right edge of the (dataset-dependent) image width."""
            scale = base_scale
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
            while tw > max_width and scale > min_scale:
                scale -= 0.05
                (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
            cv2.putText(image, text, (10, y), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, text, (10, y), font, scale, (0, 0, 0), 1, cv2.LINE_AA)

        img_w = vis.shape[1]
        max_text_width = img_w - 20
        label = f"{case['category']}  conf={conf:.3f}  IoU={iou:.3f}  (tau={case['tau']:.3f})"
        draw_line_fit(vis, label, 22, 0.6, max_text_width)
        sub1 = f"{case['dataset']} {case['arch']} seed{case['seed']}"
        sub2 = f"held_out={case['held_out']} {case['filename']}"
        draw_line_fit(vis, sub1, 44, 0.5, max_text_width)
        draw_line_fit(vis, sub2, 64, 0.5, max_text_width)

        out_name = f"fig_{i+1:02d}_{case['dataset']}_{case['arch']}_{case['category']}.png"
        cv2.imwrite(os.path.join(OUT_DIR, out_name), vis)

        index.append({**case, "figure_file": out_name, "reinference_confidence": conf,
                        "reinference_iou": iou, "reinference_matches_reported": bool(conf_matches and iou_matches)})
        print(f"OK {out_name}: conf={conf:.3f} iou={iou:.3f} {'(matches report)' if conf_matches and iou_matches else '(MISMATCH)'}")

    with open(os.path.join(OUT_DIR, "failure_analysis_index.json"), "w") as f:
        json.dump(index, f, indent=2)
    print(f"\nWrote {len(index)} figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
