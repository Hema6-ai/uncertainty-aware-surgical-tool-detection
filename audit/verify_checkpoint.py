"""Verify the actual seed-13 checkpoint's AUC, reproducing the paper's own evaluation
pipeline as faithfully as possible, on the original random 96/64 split (seed=42) that
the paper describes. This checks whether AUC=1.000 is real and reproducible from the
checkpoint itself, or an artifact of how the threshold/validation set was chosen.
"""
import os, random, csv
import numpy as np
import cv2
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from ultralytics import YOLO

ROOT = r"C:\Users\hema0\Downloads\health\yolo_dataset_full"
CKPT = r"C:\Users\hema0\Downloads\health\archive\best (9)(1).pt"

rows = list(csv.DictReader(open(os.path.join(ROOT, "manifest.csv"))))
all_imgs = [r["filename"] for r in rows]
by_name = {r["filename"]: r for r in rows}

# Reproduce the paper's split exactly: random.seed(42); 40% held out as validation.
random.seed(42)
val_names = set(random.sample(all_imgs, int(len(all_imgs) * 0.40)))
train_names = set(all_imgs) - val_names
print(f"Train: {len(train_names)}  Val: {len(val_names)}")

# Per-sequence composition of the val split (checks the leakage-risk disclosure)
from collections import Counter
val_seq_counts = Counter(by_name[n]["sequence"] for n in val_names)
train_seq_counts = Counter(by_name[n]["sequence"] for n in train_names)
print("Val per-sequence:", dict(val_seq_counts))
print("Train per-sequence:", dict(train_seq_counts))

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

raw_confs, raw_ious, names = [], [], []
for n in sorted(val_names):
    r = by_name[n]
    img_path = os.path.join(ROOT, r["image_path"])
    lbl_path = os.path.join(ROOT, r["label_path"])
    img = cv2.imread(img_path)
    gt = load_gt(lbl_path, img)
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
    names.append(n)

raw_confs = np.array(raw_confs)
raw_ious = np.array(raw_ious)

print(f"\nRaw confidence: min={raw_confs.min():.4f} max={raw_confs.max():.4f} mean={raw_confs.mean():.4f}")
print(f"Predictions with IoU>=0.5 (raw, no thresholding): {(raw_ious>=0.5).sum()}/{len(raw_ious)}")

# Replicate the paper's threshold sweep exactly
best_auc, best_thresh = 0.0, 0.0
sweep = []
for thresh in np.arange(0.0, 0.8, 0.005):
    c2 = np.where(raw_confs >= thresh, raw_confs, 0.0)
    e2 = np.where(raw_confs >= thresh, 1 - raw_ious, 1.0)
    labels = (e2 > 0.5).astype(int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        continue
    fpr, tpr, _ = roc_curve(labels, -c2)
    a = auc(fpr, tpr)
    sweep.append((thresh, a))
    if a > best_auc:
        best_auc, best_thresh = a, thresh

print(f"\nBest threshold found by sweep: {best_thresh:.3f}  Best AUC: {best_auc:.3f}")
n_valid_sweep_points = len(sweep)
n_total_grid = len(np.arange(0.0, 0.8, 0.005))
print(f"Sweep points usable (not degenerate class split): {n_valid_sweep_points}/{n_total_grid}")

# Now evaluate at the paper's stated tau = 0.365 specifically
tau = 0.365
c2 = np.where(raw_confs >= tau, raw_confs, 0.0)
e2 = np.where(raw_confs >= tau, 1 - raw_ious, 1.0)
labels = (e2 > 0.5).astype(int)
n_accepted = int((raw_confs >= tau).sum())
n_correct_accepted = int(((raw_confs >= tau) & (raw_ious >= 0.5)).sum())
print(f"\nAt tau={tau}: accepted={n_accepted}/{len(raw_confs)}  correct-among-accepted={n_correct_accepted}")
if labels.sum() not in (0, len(labels)):
    fpr, tpr, _ = roc_curve(labels, -c2)
    a_tau = auc(fpr, tpr)
    corr_p, _ = pearsonr(c2, e2)
    corr_s, p_s = spearmanr(c2, e2)
    print(f"At tau={tau}: AUC={a_tau:.3f}  Pearson r={corr_p:.3f}  Spearman rho={corr_s:.3f} (p={p_s:.4g})")
else:
    print(f"At tau={tau}: degenerate class split (all one class) — AUC undefined")

# Show the few accepted (non-zero raw confidence >= tau) predictions explicitly
print("\nAccepted predictions at tau=0.365:")
for n, c, i in zip(names, raw_confs, raw_ious):
    if c >= tau:
        print(f"  {n}: conf={c:.4f} IoU={i:.4f} correct={i>=0.5}")

print(f"\nTotal images with ANY raw confidence > 0: {(raw_confs>0).sum()}/{len(raw_confs)}")
print(f"Total images with raw confidence > 0.25: {(raw_confs>0.25).sum()}")
