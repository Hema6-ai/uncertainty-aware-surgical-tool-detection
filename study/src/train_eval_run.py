"""One run = one (dataset, held_out_sequence, seed, label_smoothing_lambda, arch) cell of
the experiment grid. Designed to run on a GPU (Kaggle), but every line is plain
Ultralytics + numpy -- no Kaggle-specific API calls, so it also runs locally for testing
on a tiny subset.

Writes a single results JSON per run -- nothing is hand-typed into any table; every
number in the eventual paper traces back to one of these files.

Usage:
    python train_eval_run.py --dataset opencas --data_root /path/to/study/data \
        --held_out OP1 --seed 13 --lam 0.1 --arch yolov8s --epochs 150 \
        --out_dir /path/to/results
"""
import os
import sys
import json
import argparse
import random
import shutil
import subprocess
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_smoothing as ls
import metrics as M
from perturbations import PERTURBATIONS, SEVERITIES

import numpy as np
import cv2


def git_hash(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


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


def build_fold_dirs(manifest_rows, train_sequences, held_out_sequence, data_root, tmp_dir):
    """manifest_rows: list of dicts with 'filename','sequence' (matching the layout both
    build_dataset.py and build_dataset_endovis.py actually produce:
    <data_root>/images/<sequence>/<filename> and <data_root>/labels/<sequence>/<stem>.txt).
    Copies into a YOLO-layout tmp dir for this fold."""
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)
    for split in ["train", "val"]:
        for sub in ["images", "labels"]:
            os.makedirs(os.path.join(tmp_dir, sub, split), exist_ok=True)

    train_rows, val_rows = [], []
    for r in manifest_rows:
        split = "train" if r["sequence"] in train_sequences else ("val" if r["sequence"] == held_out_sequence else None)
        if split is None:
            continue
        lbl_name = r["filename"].rsplit(".", 1)[0] + ".txt"
        src_img = os.path.join(data_root, "images", r["sequence"], r["filename"])
        src_lbl = os.path.join(data_root, "labels", r["sequence"], lbl_name)
        shutil.copy(src_img, os.path.join(tmp_dir, "images", split, r["filename"]))
        shutil.copy(src_lbl, os.path.join(tmp_dir, "labels", split, lbl_name))
        (train_rows if split == "train" else val_rows).append(r)

    yaml_path = os.path.join(tmp_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {tmp_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: instrument\n")
    return yaml_path, train_rows, val_rows


def collect_raw_predictions(model, rows, data_root, tmp_dir, split):
    """conf=0.001 to get every raw detection; take the single highest-confidence box per
    image (matches the single-instrument-box-per-frame annotation convention)."""
    out = []
    for r in rows:
        img_path = os.path.join(tmp_dir, "images", split, r["filename"])
        lbl_path = os.path.join(tmp_dir, "labels", split, r["filename"].rsplit(".", 1)[0] + ".txt")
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
        out.append({"filename": r["filename"], "sequence": r["sequence"], "confidence": conf, "iou": iou})
    return out


def collect_perturbation_predictions(model, rows, tmp_dir, split):
    out = {}
    for cond_name, fn in PERTURBATIONS.items():
        for sev in SEVERITIES:
            key = f"{cond_name}_sev{sev}"
            recs = []
            for r in rows:
                img_path = os.path.join(tmp_dir, "images", split, r["filename"])
                lbl_path = os.path.join(tmp_dir, "labels", split, r["filename"].rsplit(".", 1)[0] + ".txt")
                img = cv2.imread(img_path)
                gt = load_gt(lbl_path, img)
                pimg = fn(img, sev)
                res = model.predict(pimg, conf=0.001, verbose=False)
                if len(res[0].boxes) > 0:
                    idx = int(res[0].boxes.conf.argmax())
                    conf = float(res[0].boxes.conf.cpu().numpy()[idx])
                    box = res[0].boxes.xyxy.cpu().numpy()[idx]
                    iou = compute_iou(box, gt)
                else:
                    conf, iou = 0.0, 0.0
                recs.append({"filename": r["filename"], "confidence": conf, "iou": iou})
            out[key] = recs
    return out


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["opencas", "endovis"])
    ap.add_argument("--manifest_csv", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--held_out", required=True, help="sequence id used as the outer-fold test set")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lam", type=float, required=True, help="label smoothing lambda, 0.0 = disabled")
    ap.add_argument("--arch", default="yolov8s", choices=["yolov8s", "yolov8m"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_dir", default=None)
    ap.add_argument("--run_perturbations", action="store_true")
    return ap


def run(args):
    """Core logic, callable directly with an argparse.Namespace (or any object with the
    same attributes) -- used both by main() below (CLI) and by Kaggle batch runners that
    construct args programmatically from a JSON config instead of sys.argv."""
    random.seed(args.seed)
    np.random.seed(args.seed)

    manifest_rows = list(csv.DictReader(open(args.manifest_csv)))
    sequences = sorted({r["sequence"] for r in manifest_rows})
    assert args.held_out in sequences, f"{args.held_out} not in {sequences}"
    train_sequences = [s for s in sequences if s != args.held_out]

    # IMPORTANT: default tmp_dir is OUTSIDE out_dir (e.g. /tmp on Kaggle), so the copied
    # fold images never get swept up as kernel "output" -- only results JSON + best.pt
    # (written below) get persisted, keeping `kaggle kernels output` fast.
    default_tmp_root = "/tmp" if os.path.isdir("/tmp") else args.out_dir
    tmp_dir = args.tmp_dir or os.path.join(default_tmp_root, f"_fold_{args.dataset}_{args.held_out}_{args.seed}_{args.lam}")
    yaml_path, train_rows, val_rows = build_fold_dirs(manifest_rows, train_sequences, args.held_out, args.data_root, tmp_dir)

    # inner split of the training sequences for tau/temperature tuning (never touches held_out)
    inner_val_frac = 0.2
    rng = random.Random(args.seed)
    train_rows_shuffled = train_rows[:]
    rng.shuffle(train_rows_shuffled)
    n_inner_val = max(1, int(len(train_rows_shuffled) * inner_val_frac))
    inner_val_rows = train_rows_shuffled[:n_inner_val]
    inner_train_rows = train_rows_shuffled[n_inner_val:]

    ls.apply_label_smoothing_patch()
    ls.set_label_smoothing(args.lam)

    from ultralytics import YOLO
    run_name = f"{args.dataset}_{args.held_out}_seed{args.seed}_lam{args.lam}_{args.arch}"
    # Training artifacts (batch-sample images, plots, last.pt, etc.) go under the same
    # transient tmp root as the fold's copied images -- NOT args.out_dir -- so only the
    # results JSON and the one best.pt checkpoint (copied out explicitly below) get
    # persisted as kernel output. Keeps `kaggle kernels output` fast at full-grid scale.
    runs_project_dir = os.path.join(default_tmp_root, "runs")
    model = YOLO(f"{args.arch}.pt")
    model.train(
        data=yaml_path, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, seed=args.seed, workers=4, verbose=False,
        project=runs_project_dir, name=run_name, exist_ok=True,
        lr0=0.005, lrf=0.01, optimizer="AdamW", weight_decay=0.001, warmup_epochs=5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0, mixup=0.1,
    )

    weights_path = os.path.join(runs_project_dir, run_name, "weights", "best.pt")
    eval_model = YOLO(weights_path)

    # tau selection on inner-train vs inner-val (never the held-out test sequence)
    inner_val_preds = collect_raw_predictions(eval_model, inner_val_rows, args.data_root, tmp_dir, "train")
    tau, youden_j = M.pick_tau_on_trainval(
        [p["confidence"] for p in inner_val_preds], [p["iou"] for p in inner_val_preds])

    # final, single evaluation on the held-out sequence
    test_preds = collect_raw_predictions(eval_model, val_rows, args.data_root, tmp_dir, "val")
    confs = [p["confidence"] for p in test_preds]
    ious = [p["iou"] for p in test_preds]

    result = {
        "dataset": args.dataset, "held_out_sequence": args.held_out, "seed": args.seed,
        "label_smoothing_lambda": args.lam, "arch": args.arch, "epochs": args.epochs,
        "imgsz": args.imgsz, "git_hash_study": git_hash(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "n_train": len(inner_train_rows), "n_inner_val": len(inner_val_rows), "n_test": len(val_rows),
        "tau_selected_on_trainval": tau, "youden_j_at_tau": youden_j,
        "test_predictions": test_preds,
        "metrics": {
            "error_detection_auroc": M.error_detection_auroc(confs, ious),
            "error_detection_aupr": M.error_detection_aupr(confs, ious),
            "aurc": M.risk_coverage_curve(confs, ious)[2],
            "selective_risk_at_coverage": {
                str(c): M.selective_risk_at_coverage(confs, ious, c) for c in [0.9, 0.7, 0.5, 0.3]
            },
            "ece": M.detection_aware_ece(confs, ious)[0],
            "brier": M.brier_score(confs, ious),
            "confident_wrong_rate": M.confident_wrong_rate(confs, ious, tau)[0],
            "n_confident_wrong": M.confident_wrong_rate(confs, ious, tau)[1],
            "precision_recall_at_tau": dict(zip(
                ["precision", "recall", "n_accepted"], M.precision_recall_at_tau(confs, ious, tau))),
            "raw_recall_iou50_no_threshold": float(np.mean(np.array(ious) >= 0.5)),
        },
    }

    if args.run_perturbations:
        pert_preds = collect_perturbation_predictions(eval_model, val_rows, tmp_dir, "val")
        pert_metrics = {}
        for key, recs in pert_preds.items():
            pc = [r["confidence"] for r in recs]
            pi = [r["iou"] for r in recs]
            pert_metrics[key] = {
                "error_detection_auroc": M.error_detection_auroc(pc, pi),
                "abstention_rate": float(np.mean(np.array(pc) < tau)),
                "confident_wrong_rate": M.confident_wrong_rate(pc, pi, tau)[0],
                "mean_confidence": float(np.mean(pc)),
                "mean_iou": float(np.mean(pi)),
            }
        result["perturbation_metrics"] = pert_metrics

    # Persist only the trained checkpoint (needed later for the deep-ensemble baseline) --
    # everything else under runs_project_dir (training-batch images, plots, last.pt) stays
    # in the transient tmp root and is discarded when the kernel session ends.
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_out_path = os.path.join(ckpt_dir, f"{run_name}.pt")
    shutil.copy(weights_path, ckpt_out_path)
    result["checkpoint_path"] = ckpt_out_path

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"result_{run_name}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {out_path}")
    print(json.dumps(result["metrics"], indent=2))
    return result


def main():
    args = build_argparser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
