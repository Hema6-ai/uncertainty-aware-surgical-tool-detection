"""Honest AUC: does raw confidence rank correct (IoU>=0.5) detections above incorrect
ones, using ALL 64 raw predictions as-is -- no threshold gating, no zeroing, no search.
This is what "AUC" should mean if it's claiming confidence is a useful uncertainty signal.
"""
import os, random, csv
import numpy as np
import cv2
from sklearn.metrics import roc_curve, auc, roc_auc_score, average_precision_score
from scipy.stats import pearsonr, spearmanr
from ultralytics import YOLO

ROOT = r"C:\Users\hema0\Downloads\health\yolo_dataset_full"
CKPT = r"C:\Users\hema0\Downloads\health\archive\best (9)(1).pt"

rows = list(csv.DictReader(open(os.path.join(ROOT, "manifest.csv"))))
all_imgs = [r["filename"] for r in rows]
by_name = {r["filename"]: r for r in rows}

random.seed(42)
val_names = sorted(random.sample(all_imgs, int(len(all_imgs) * 0.40)))

def load_gt(label_path, img):
    h, w = img.shape[:2]
    with open(label_path) as f:
        _, x, y, bw, bh = map(float, f.readline().split())
    return np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])

def compute_iou(box1, box2):
    x1 = max(float(box1[0]), float(box2[0])); y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2])); y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

model = YOLO(CKPT)
raw_confs, raw_ious = [], []
for n in val_names:
    r = by_name[n]
    img = cv2.imread(os.path.join(ROOT, r["image_path"]))
    gt = load_gt(os.path.join(ROOT, r["label_path"]), img)
    res = model.predict(img, conf=0.001, verbose=False)
    if len(res[0].boxes) > 0:
        idx = int(res[0].boxes.conf.argmax())
        conf = float(res[0].boxes.conf.cpu().numpy()[idx])
        box = res[0].boxes.xyxy.cpu().numpy()[idx]
        iou = compute_iou(box, gt)
    else:
        conf, iou = 0.0, 0.0
    raw_confs.append(conf)
    raw_ious.append(iou)

raw_confs = np.array(raw_confs)
raw_ious = np.array(raw_ious)
labels_correct = (raw_ious >= 0.5).astype(int)

print(f"N images: {len(raw_confs)}")
print(f"Correct (IoU>=0.5), unthresholded: {labels_correct.sum()}/{len(labels_correct)}")
print(f"Confidence range: [{raw_confs.min():.4f}, {raw_confs.max():.4f}], mean={raw_confs.mean():.4f}")

# Honest AUC: raw confidence as score, raw correctness as label, no gating/search
auc_honest = roc_auc_score(labels_correct, raw_confs)
ap_honest = average_precision_score(labels_correct, raw_confs)
corr_p, _ = pearsonr(raw_confs, raw_ious)
corr_s, p_s = spearmanr(raw_confs, raw_ious)

print(f"\n=== HONEST METRICS (raw confidence vs raw IoU>=0.5, no thresholding) ===")
print(f"ROC-AUC            : {auc_honest:.3f}")
print(f"Average Precision  : {ap_honest:.3f}")
print(f"Pearson r (conf,IoU): {corr_p:.3f}")
print(f"Spearman rho        : {corr_s:.3f}  (p={p_s:.4g})")

# For comparison: AUC at the paper's own chosen EVAL_CONF=0.365 (fixed, not searched this time)
tau = 0.365
labels_gated = np.where(raw_confs >= tau, labels_correct, 0)  # abstained = failure by convention
c_gated = np.where(raw_confs >= tau, raw_confs, 0.0)
if labels_gated.sum() not in (0, len(labels_gated)):
    auc_gated = roc_auc_score(1 - labels_gated, -(-c_gated))  # keep same direction as paper (predict failure)
print(f"\nFor reference, at the paper's fixed tau=0.365, {int((raw_confs>=tau).sum())}/64 images are 'accepted'.")
