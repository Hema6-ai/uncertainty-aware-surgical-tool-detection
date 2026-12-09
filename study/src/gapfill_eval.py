"""Phase 5b items A1 (cross-dataset shift), A2 (perturbations), A3 (TTA-variance) -- shared
evaluation logic, written once so both the local validation run and the Kaggle kernel
(study/kaggle/gapfill_kernel/) import the exact same code instead of risking drift between
a "tested locally" version and a "deployed on Kaggle" version.

Design decisions (not fully specified by the Phase 5b prompt, recorded here):

- Scope: evaluated on the 480-checkpoint NATIVE grid (YOLOv8s + YOLOv8m, all held-outs x
  seeds x lambdas) -- not the 60-checkpoint MC-Dropout grid, which already has its own
  dedicated comparison (run_mcdropout_analysis.py) and isn't part of the lambda/architecture
  sweep this gap-fill extends.
- Cross-dataset shift: a checkpoint trained on dataset D is evaluated on EVERY image of the
  OTHER dataset (not just a held-out fold of it) -- the whole other dataset is out-of-domain
  regardless of which sequence was held out during training.
- Perturbations: run on the checkpoint's OWN held-out test sequence (6 types x 3 severities,
  see perturbations.py for why 6 not 7 -- "Original" is the already-computed native test
  result, not a 7th perturbation). Perturbations are pixel-level only (blur, noise,
  occlusion, illumination, smoke, motion blur) -- none of them move the object, so the GT
  box is unchanged and IoU is computed against it exactly as for the native result.
- TTA: 5 views -- Original, HorizontalFlip, Brighter, Darker, SlightBlur -- chosen so only
  HFlip needs a box coordinate transform (simple x-mirror) to compute IoU correctly; the
  other three are pixel-level like the perturbations above. Geometric augmentations
  (rotation, scale) were considered and dropped: the extra inverse-transform code required
  to keep IoU computation correct outweighed the added diversity of the TTA signal for this
  module's purpose (measuring confidence variance across views, not exhaustive augmentation
  coverage).
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_eval_run import load_gt, compute_iou
from perturbations import PERTURBATIONS, SEVERITIES


def predict_one(model, img, gt_box):
    res = model.predict(img, conf=0.001, verbose=False)
    if len(res[0].boxes) == 0:
        return 0.0, 0.0
    idx = int(res[0].boxes.conf.argmax())
    conf = float(res[0].boxes.conf.cpu().numpy()[idx])
    box = res[0].boxes.xyxy.cpu().numpy()[idx]
    return conf, compute_iou(box, gt_box)


def tta_views(img):
    """Returns {view_name: (augmented_img, gt_box_transform_fn)}. gt_box_transform_fn maps
    the ORIGINAL gt_box into this view's coordinate frame (identity for pixel-level views;
    x-mirror for hflip) so predict_one's IoU is always computed in a consistent frame."""
    h, w = img.shape[:2]
    identity = lambda box: box

    def hflip_box(box):
        x1, y1, x2, y2 = box
        return np.array([w - x2, y1, w - x1, y2])

    return {
        "original": (img, identity),
        "hflip": (cv2.flip(img, 1), hflip_box),
        "brighter": (cv2.convertScaleAbs(img, alpha=1.0, beta=30), identity),
        "darker": (cv2.convertScaleAbs(img, alpha=1.0, beta=-30), identity),
        "slight_blur": (cv2.GaussianBlur(img, (5, 5), 0), identity),
    }


def eval_cross_dataset(model, manifest_rows, data_root):
    """manifest_rows: ALL rows of the OTHER dataset's manifest (every sequence, not a fold
    subset). Returns a list of {filename, sequence, confidence, iou}."""
    out = []
    for r in manifest_rows:
        img_path = os.path.join(data_root, "images", r["sequence"], r["filename"])
        lbl_path = os.path.join(data_root, "labels", r["sequence"], r["filename"].rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        gt = load_gt(lbl_path, img)
        conf, iou = predict_one(model, img, gt)
        out.append({"filename": r["filename"], "sequence": r["sequence"], "confidence": conf, "iou": iou})
    return out


def eval_perturbations(model, test_rows, data_root, tmp_dir, split):
    """test_rows: this checkpoint's own held-out test rows. Returns
    {perturbation_name: {severity: [{filename, confidence, iou}, ...]}}."""
    out = {}
    for name, fn in PERTURBATIONS.items():
        out[name] = {}
        for sev in SEVERITIES:
            recs = []
            for r in test_rows:
                img_path = os.path.join(tmp_dir, "images", split, r["filename"])
                lbl_path = os.path.join(tmp_dir, "labels", split, r["filename"].rsplit(".", 1)[0] + ".txt")
                img = cv2.imread(img_path)
                gt = load_gt(lbl_path, img)
                pimg = fn(img, sev)
                conf, iou = predict_one(model, pimg, gt)
                recs.append({"filename": r["filename"], "confidence": conf, "iou": iou})
            out[name][str(sev)] = recs
    return out


def eval_tta(model, test_rows, tmp_dir, split):
    """test_rows: this checkpoint's own held-out test rows. Returns per-image records with
    each view's confidence/IoU plus the TTA mean confidence and variance across views."""
    out = []
    for r in test_rows:
        img_path = os.path.join(tmp_dir, "images", split, r["filename"])
        lbl_path = os.path.join(tmp_dir, "labels", split, r["filename"].rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        gt = load_gt(lbl_path, img)
        views = tta_views(img)
        per_view = {}
        for view_name, (vimg, box_transform) in views.items():
            vgt = box_transform(gt)
            conf, iou = predict_one(model, vimg, vgt)
            per_view[view_name] = {"confidence": conf, "iou": iou}
        confs = np.array([v["confidence"] for v in per_view.values()])
        out.append({"filename": r["filename"], "sequence": r["sequence"], "views": per_view,
                     "tta_mean_confidence": float(np.mean(confs)), "tta_variance": float(np.var(confs)),
                     "original_iou": per_view["original"]["iou"]})
    return out
