"""Pure data-prep (no training, no GPU -- run locally, same as build_dataset.py /
build_dataset_endovis.py): for every image in both datasets, build one bounding box per
individual visible instrument, instead of build_dataset.py's single merged box, so the
Kaggle per-instrument sensitivity analysis can score each prediction against the *best*
matching individual instrument rather than only the merged box.

OpenCAS: raw masks at <OP>/Masks/img_<NN>_instrument.png are binary (0 = background,
nonzero = any instrument) with no per-instance value distinction (confirmed by inspection:
only two unique values, 0 and 20). Connected-component analysis on the binarized mask
separates spatially distinct instruments (confirmed by sampling: most frames have exactly
one component, but a meaningful fraction have 2-3, so this is not a no-op).

EndoVis 2017: label .bmp files are multi-valued (confirmed by inspection: small integers
like {0,1,2,7}), and the same nonzero value persists across consecutive frames within a
sequence and disappears when that instrument leaves the frame -- consistent with per-value
being a tracked instrument identity, not an instrument "part" label (which would vary
within a single instrument's own mask). Per instrument box = per unique nonzero value,
split further by connected components in case of an within-frame occlusion gap.

Output: study/results/per_instrument_boxes_opencas.json,
study/results/per_instrument_boxes_endovis.json
    {filename: {"image_w": W, "image_h": H, "boxes": [[x1,y1,x2,y2], ...]}}  (pixel coords)
"""
import os
import csv
import json

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
RESULTS_OUT = os.path.join(HERE, "results")

# Set these to your local dataset locations (see build_dataset.py / build_dataset_endovis.py).
OPENCAS_SRC = r"/path/to/Segmentation_Rigid_Training/Segmentation_Rigid_Training/Training"
ENDOVIS_SRC_LBL = r"/path/to/endovis_images/endovis2017/train/label"


def boxes_from_binary_mask(mask_bin):
    n, labels = cv2.connectedComponents(mask_bin.astype(np.uint8))
    boxes = []
    for comp_id in range(1, n):
        ys, xs = np.nonzero(labels == comp_id)
        if len(xs) < 5:  # drop tiny noise specks
            continue
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    return boxes


def build_opencas():
    out = {}
    manifest = list(csv.DictReader(open(os.path.join(HERE, "data", "manifest.csv"))))
    for row in manifest:
        out_name, op = row["filename"], row["sequence"]
        mask_dir = os.path.join(OPENCAS_SRC, op, "Masks")
        # out_name is "<OP>_img_<NN>_raw.png"; the original raw filename (without the OP
        # prefix build_dataset.py added) carries the frame token build_dataset.py used.
        orig_name = out_name[len(op) + 1:]  # strip "<OP>_"
        frame_tok = orig_name.split("_")[1] if "_" in orig_name else None
        if frame_tok is None:
            continue
        inst_path = os.path.join(mask_dir, f"img_{frame_tok}_instrument.png")
        if not os.path.exists(inst_path):
            continue
        m = cv2.imread(inst_path, 0)
        if m is None:
            continue
        h, w = m.shape[:2]
        boxes = boxes_from_binary_mask(m > 0)
        out[out_name] = {"image_w": w, "image_h": h, "boxes": boxes}
    return out


def build_endovis():
    out = {}
    manifest = list(csv.DictReader(open(os.path.join(HERE, "data_endovis", "manifest.csv"))))
    for row in manifest:
        out_name = row["filename"]  # "seq_<N>_frame<FFF>.png" per build_dataset_endovis.py
        orig_bmp = out_name.replace(".png", ".bmp")
        lbl_path = os.path.join(ENDOVIS_SRC_LBL, orig_bmp)
        if not os.path.exists(lbl_path):
            continue
        m = cv2.imread(lbl_path, 0)
        if m is None:
            continue
        h, w = m.shape[:2]
        boxes = []
        for val in np.unique(m):
            if val == 0:
                continue
            boxes.extend(boxes_from_binary_mask(m == val))
        out[out_name] = {"image_w": w, "image_h": h, "boxes": boxes}
    return out


def main():
    opencas = build_opencas()
    endovis = build_endovis()

    with open(os.path.join(RESULTS_OUT, "per_instrument_boxes_opencas.json"), "w") as f:
        json.dump(opencas, f)
    with open(os.path.join(RESULTS_OUT, "per_instrument_boxes_endovis.json"), "w") as f:
        json.dump(endovis, f)

    n_multi_opencas = sum(1 for v in opencas.values() if len(v["boxes"]) > 1)
    n_multi_endovis = sum(1 for v in endovis.values() if len(v["boxes"]) > 1)
    print(f"OpenCAS: {len(opencas)} images, {n_multi_opencas} with >1 instrument box")
    print(f"EndoVis: {len(endovis)} images, {n_multi_endovis} with >1 instrument box")


if __name__ == "__main__":
    main()
