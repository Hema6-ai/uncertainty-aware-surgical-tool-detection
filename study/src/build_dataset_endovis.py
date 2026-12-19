"""Builds the EndoVis 2017 YOLO dataset from the extracted Kaggle mirror
(`<data_root>/endovis_images/endovis2017/train/{image,label}`), same single-class (all
instruments merged into one box) convention as OpenCAS, for a like-for-like comparison.
Masks are multi-valued (background=0, instrument parts/types>0 depending on sub-task) --
any nonzero pixel is treated as "instrument" here, matching the single-class design.

Produces:
    study/data_endovis/images/<seq>/*.png
    study/data_endovis/labels/<seq>/*.txt
    study/data_endovis/manifest.csv   (filename, sequence)
    study/results/splits_endovis.json (LOSO fold membership over seq_1..seq_8)
"""
import os
import csv
import json
import cv2
import numpy as np

# Set these to your local extraction of the EndoVis 2017 Kaggle mirror.
SRC_IMG = r"/path/to/endovis_images/endovis2017/train/image"
SRC_LBL = r"/path/to/endovis_images/endovis2017/train/label"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
DATA_OUT = os.path.join(HERE, "data_endovis")
RESULTS_OUT = os.path.join(HERE, "results")


def build():
    os.makedirs(os.path.join(DATA_OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(DATA_OUT, "labels"), exist_ok=True)
    os.makedirs(RESULTS_OUT, exist_ok=True)

    manifest = []
    skipped_empty = 0
    files = sorted(os.listdir(SRC_IMG))
    for fname in files:
        if not fname.endswith(".bmp"):
            continue
        # filenames: seq_<N>_frame<FFF>.bmp
        parts = fname.replace(".bmp", "").split("_")
        seq_id = f"seq_{parts[1]}"

        img_path = os.path.join(SRC_IMG, fname)
        lbl_path = os.path.join(SRC_LBL, fname)
        if not os.path.isfile(lbl_path):
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(lbl_path, 0)
        if img is None or mask is None:
            continue
        h, w = img.shape[:2]

        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            skipped_empty += 1
            continue

        x1, y1 = max(0, xs.min()), max(0, ys.min())
        x2, y2 = min(w - 1, xs.max()), min(h - 1, ys.max())

        xc, yc = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h

        os.makedirs(os.path.join(DATA_OUT, "images", seq_id), exist_ok=True)
        os.makedirs(os.path.join(DATA_OUT, "labels", seq_id), exist_ok=True)

        out_name = fname.replace(".bmp", ".png")
        cv2.imwrite(os.path.join(DATA_OUT, "images", seq_id, out_name), img)
        with open(os.path.join(DATA_OUT, "labels", seq_id, out_name.replace(".png", ".txt")), "w") as f:
            f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        manifest.append({"filename": out_name, "sequence": seq_id})

    with open(os.path.join(DATA_OUT, "manifest.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=["filename", "sequence"])
        w_.writeheader()
        w_.writerows(manifest)

    sequences = sorted({m["sequence"] for m in manifest}, key=lambda s: int(s.split("_")[1]))
    folds = []
    for held_out in sequences:
        train_seqs = [s for s in sequences if s != held_out]
        fold = {
            "held_out_sequence": held_out,
            "train_sequences": train_seqs,
            "n_train_images": sum(1 for m in manifest if m["sequence"] in train_seqs),
            "n_val_images": sum(1 for m in manifest if m["sequence"] == held_out),
        }
        folds.append(fold)
        print(f"Fold (held-out={held_out}): train={fold['n_train_images']}, val={fold['n_val_images']}")

    with open(os.path.join(RESULTS_OUT, "splits_endovis.json"), "w") as f:
        json.dump({"sequences": sequences, "loso_folds": folds, "total_images": len(manifest),
                    "skipped_empty_mask_frames": skipped_empty}, f, indent=2)

    print(f"\nTotal images with >=1 instrument pixel: {len(manifest)}")
    print(f"Skipped (empty mask): {skipped_empty}")
    return manifest, folds


if __name__ == "__main__":
    build()
