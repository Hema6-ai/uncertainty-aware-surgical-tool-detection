"""One run = one (dataset, held_out_sequence, seed, arch) cell of the MC-Dropout grid arm.
Separate script from train_eval_run.py (not a --flag on it) because the evaluation path is
genuinely different: every test/inner-val image needs one clean (dropout off) pass PLUS
N stochastic (dropout on) passes, instead of train_eval_run.py's single pass per image.

No label-smoothing crossing: this arm trains at the lambda=0.0 baseline only (label
smoothing was already shown to have no significant AUROC effect in the main grid -- see
PREREG.md's Statistics section -- so crossing it with MC-Dropout would only multiply GPU
cost without a clear hypothesis to test).

See mc_dropout.py's module docstring for why this needs a CLASS-level patch on
Detect.forward (not an instance-level forward_pre_hook) to actually survive Ultralytics'
internal model reconstruction during .train() -- verified locally via
test_mc_dropout_training.py before any GPU time was spent on this.

Confidence/correctness convention (for comparability with the other arms' metrics.py
usage): "confidence" = mean of the N stochastic (dropout-on) passes' confidence (the
MC-Dropout predictive mean); "iou" = the IoU of the single clean (dropout-off) pass's box
(keeps "correctness" identically defined across every arm in this project -- only the
confidence SIGNAL differs by method). "mc_dropout_variance" is recorded separately as the
epistemic-uncertainty signal, and "mc_dropout_clean_confidence" for reference.
"""
import os
import sys
import json
import argparse
import random
import shutil
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_smoothing as ls
import mc_dropout as mcd
import metrics as M
from train_eval_run import git_hash, load_gt, compute_iou, build_fold_dirs

import numpy as np
import cv2


def collect_mc_dropout_predictions(model, rows, data_root, tmp_dir, split, p, n_samples):
    out = []
    for r in rows:
        img_path = os.path.join(tmp_dir, "images", split, r["filename"])
        lbl_path = os.path.join(tmp_dir, "labels", split, r["filename"].rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        gt = load_gt(lbl_path, img)

        mcd.set_mc_dropout(p, active=False)
        res = model.predict(img, conf=0.001, verbose=False)
        if len(res[0].boxes) > 0:
            idx = int(res[0].boxes.conf.argmax())
            clean_conf = float(res[0].boxes.conf.cpu().numpy()[idx])
            clean_box = res[0].boxes.xyxy.cpu().numpy()[idx]
            clean_iou = compute_iou(clean_box, gt)
        else:
            clean_conf, clean_iou = 0.0, 0.0

        samples = mcd.mc_dropout_predict(model, img, n_samples=n_samples, p=p, conf=0.001)
        sample_confs = [c for c, _ in samples]
        mean_conf = float(np.mean(sample_confs))
        var_conf = float(np.var(sample_confs))

        out.append({"filename": r["filename"], "sequence": r["sequence"],
                     "confidence": mean_conf, "iou": clean_iou,
                     "mc_dropout_variance": var_conf, "mc_dropout_clean_confidence": clean_conf})
    return out


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["opencas", "endovis"])
    ap.add_argument("--manifest_csv", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--held_out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arch", default="yolov8s", choices=["yolov8s", "yolov8m"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_dir", default=None)
    ap.add_argument("--mc_dropout_p", type=float, default=0.2)
    ap.add_argument("--mc_dropout_n_samples", type=int, default=10)
    return ap


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)

    manifest_rows = list(csv.DictReader(open(args.manifest_csv)))
    sequences = sorted({r["sequence"] for r in manifest_rows})
    assert args.held_out in sequences, f"{args.held_out} not in {sequences}"
    train_sequences = [s for s in sequences if s != args.held_out]

    default_tmp_root = "/tmp" if os.path.isdir("/tmp") else args.out_dir
    tmp_dir = args.tmp_dir or os.path.join(default_tmp_root, f"_fold_mcdropout_{args.dataset}_{args.held_out}_{args.seed}")
    yaml_path, train_rows, val_rows = build_fold_dirs(manifest_rows, train_sequences, args.held_out, args.data_root, tmp_dir)

    inner_val_frac = 0.2
    rng = random.Random(args.seed)
    train_rows_shuffled = train_rows[:]
    rng.shuffle(train_rows_shuffled)
    n_inner_val = max(1, int(len(train_rows_shuffled) * inner_val_frac))
    inner_val_rows = train_rows_shuffled[:n_inner_val]
    inner_train_rows = train_rows_shuffled[n_inner_val:]

    ls.apply_label_smoothing_patch()
    ls.set_label_smoothing(0.0)  # this arm is the lambda=0.0 baseline, see module docstring
    mcd.apply_mc_dropout_patch()
    mcd.set_mc_dropout(args.mc_dropout_p, active=True)  # dropout active for the whole training loop

    from ultralytics import YOLO
    run_name = f"mcdropout_{args.dataset}_{args.held_out}_seed{args.seed}_{args.arch}"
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

    inner_val_preds = collect_mc_dropout_predictions(
        eval_model, inner_val_rows, args.data_root, tmp_dir, "train", args.mc_dropout_p, args.mc_dropout_n_samples)
    tau, youden_j = M.pick_tau_on_trainval(
        [p_["confidence"] for p_ in inner_val_preds], [p_["iou"] for p_ in inner_val_preds])

    test_preds = collect_mc_dropout_predictions(
        eval_model, val_rows, args.data_root, tmp_dir, "val", args.mc_dropout_p, args.mc_dropout_n_samples)
    confs = [p_["confidence"] for p_ in test_preds]
    ious = [p_["iou"] for p_ in test_preds]

    result = {
        "method": "mc_dropout", "mc_dropout_p": args.mc_dropout_p, "mc_dropout_n_samples": args.mc_dropout_n_samples,
        "dataset": args.dataset, "held_out_sequence": args.held_out, "seed": args.seed,
        "arch": args.arch, "epochs": args.epochs, "imgsz": args.imgsz,
        "git_hash_study": git_hash(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "n_train": len(inner_train_rows), "n_inner_val": len(inner_val_rows), "n_test": len(val_rows),
        "tau_selected_on_trainval": tau, "youden_j_at_tau": youden_j,
        "inner_val_predictions": inner_val_preds, "test_predictions": test_preds,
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
