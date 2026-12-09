"""Rebuild the YOLO dataset from the raw OpenCAS/EndoVis masks, with sequence labels retained
so a sequence-grouped split can be built (the random image-level split in the original notebook
is one of the audit findings this is meant to fix).

Source: C:\\Users\\hema0\\Segmentation_Rigid_Training\\Segmentation_Rigid_Training\\Training
Output: C:\\Users\\hema0\\Downloads\\health\\yolo_dataset_full\\
    images/<OPn>/img_XX.png
    labels/<OPn>/img_XX.txt
    manifest.csv  (filename, sequence, path)
"""
import os
import cv2
import numpy as np
import csv

SRC = r"C:\Users\hema0\Segmentation_Rigid_Training\Segmentation_Rigid_Training\Training"
OUT = r"C:\Users\hema0\Downloads\health\yolo_dataset_full"

os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)

manifest = []
corrected = 0

for op in sorted(os.listdir(SRC)):
    op_path = os.path.join(SRC, op)
    raw_path = os.path.join(op_path, "Raw")
    mask_path = os.path.join(op_path, "Masks")
    if not os.path.isdir(raw_path) or not os.path.isdir(mask_path):
        continue

    os.makedirs(os.path.join(OUT, "images", op), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", op), exist_ok=True)

    for img_file in sorted(os.listdir(raw_path)):
        if not img_file.endswith(".png"):
            continue
        img_full = os.path.join(raw_path, img_file)
        image = cv2.imread(img_full)
        if image is None:
            continue
        h, w = image.shape[:2]

        # frame id is the token after the first underscore, e.g. img_03_raw.png -> "03"
        parts = img_file.split("_")
        frame_tok = parts[1] if len(parts) > 1 else None

        mask_files = [m for m in os.listdir(mask_path) if frame_tok and frame_tok in m]

        xs_min, ys_min, xs_max, ys_max = [], [], [], []
        for mf in mask_files:
            m = cv2.imread(os.path.join(mask_path, mf), 0)
            if m is None:
                continue
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            xs_min.append(xs.min()); xs_max.append(xs.max())
            ys_min.append(ys.min()); ys_max.append(ys.max())

        if not xs_min:
            continue  # no instrument visible in this frame; skip (matches original single-box pipeline)

        x1, y1, x2, y2 = min(xs_min), min(ys_min), max(xs_max), max(ys_max)

        # corrupt-label fix: clip to image bounds
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w - 1, x2), min(h - 1, y2)
        if (x1c, y1c, x2c, y2c) != (x1, y1, x2, y2):
            corrected += 1

        xc = ((x1c + x2c) / 2) / w
        yc = ((y1c + y2c) / 2) / h
        bw = (x2c - x1c) / w
        bh = (y2c - y1c) / h

        out_img_name = f"{op}_{img_file}"
        out_lbl_name = out_img_name.replace(".png", ".txt")

        cv2.imwrite(os.path.join(OUT, "images", op, out_img_name), image)
        with open(os.path.join(OUT, "labels", op, out_lbl_name), "w") as f:
            f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        manifest.append({
            "filename": out_img_name,
            "sequence": op,
            "image_path": os.path.join("images", op, out_img_name),
            "label_path": os.path.join("labels", op, out_lbl_name),
        })

with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "sequence", "image_path", "label_path"])
    writer.writeheader()
    writer.writerows(manifest)

print(f"Total frames with >=1 instrument: {len(manifest)}")
print(f"Corrected (clipped) labels: {corrected}")
from collections import Counter
print("Per-sequence counts:", Counter(m["sequence"] for m in manifest))
