"""Fresh, clean rebuild of the OpenCAS YOLO dataset from the raw masks -- written from
scratch for this study (no code reused from the old notebook). Produces:
    study/data/images/<OP>/*.png
    study/data/labels/<OP>/*.txt
    study/data/manifest.csv   (filename, sequence)
    study/results/splits.json (LOSO fold membership, printed + saved as leakage proof)

Run locally -- this is data prep, not training, so it's fine on CPU.
"""
import os
import csv
import json
import cv2
import numpy as np

SRC = r"C:\Users\hema0\Segmentation_Rigid_Training\Segmentation_Rigid_Training\Training"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
DATA_OUT = os.path.join(HERE, "data")
RESULTS_OUT = os.path.join(HERE, "results")


def build():
    os.makedirs(os.path.join(DATA_OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(DATA_OUT, "labels"), exist_ok=True)
    os.makedirs(RESULTS_OUT, exist_ok=True)

    manifest = []
    for op in sorted(os.listdir(SRC)):
        op_path = os.path.join(SRC, op)
        raw_path = os.path.join(op_path, "Raw")
        mask_path = os.path.join(op_path, "Masks")
        if not os.path.isdir(raw_path) or not os.path.isdir(mask_path):
            continue

        os.makedirs(os.path.join(DATA_OUT, "images", op), exist_ok=True)
        os.makedirs(os.path.join(DATA_OUT, "labels", op), exist_ok=True)

        for img_file in sorted(os.listdir(raw_path)):
            if not img_file.endswith(".png"):
                continue
            image = cv2.imread(os.path.join(raw_path, img_file))
            if image is None:
                continue
            h, w = image.shape[:2]

            frame_tok = img_file.split("_")[1] if "_" in img_file else None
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
                continue

            x1, y1 = max(0, min(xs_min)), max(0, min(ys_min))
            x2, y2 = min(w - 1, max(xs_max)), min(h - 1, max(ys_max))

            xc, yc = ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h

            out_name = f"{op}_{img_file}"
            cv2.imwrite(os.path.join(DATA_OUT, "images", op, out_name), image)
            with open(os.path.join(DATA_OUT, "labels", op, out_name.replace(".png", ".txt")), "w") as f:
                f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            manifest.append({"filename": out_name, "sequence": op})

    with open(os.path.join(DATA_OUT, "manifest.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=["filename", "sequence"])
        w_.writeheader()
        w_.writerows(manifest)

    sequences = sorted({m["sequence"] for m in manifest})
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
        print(f"Fold (held-out={held_out}): train={fold['n_train_images']} imgs from "
              f"{train_seqs}, val={fold['n_val_images']} imgs from [{held_out}]")

    with open(os.path.join(RESULTS_OUT, "splits.json"), "w") as f:
        json.dump({"sequences": sequences, "loso_folds": folds, "total_images": len(manifest)}, f, indent=2)

    print(f"\nTotal images: {len(manifest)}")
    return manifest, folds


if __name__ == "__main__":
    build()
