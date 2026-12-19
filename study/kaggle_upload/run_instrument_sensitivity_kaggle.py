"""Runs on Kaggle GPU. For every task in inference_task_manifest.json, loads the checkpoint,
runs inference (conf=0.001, top-1 box by confidence -- identical settings to
train_eval_run.py's collect_raw_predictions, for consistency with the original evaluation),
and for each image records: predicted box (xyxy pixels), confidence, merged-box IoU (sanity
check against the dataset's own single-merged-box GT, same formula as the original study),
any-instrument IoU (max IoU against each individual instrument box for that image, from
per_instrument_boxes_<dataset>.json), and the predicted box's area as a fraction of the frame.

Progress is checkpointed every 20 tasks to /kaggle/working/sensitivity_progress.json so a
Kaggle session restart does not lose completed work -- rerun this script and it resumes.

Inputs (expected as Kaggle dataset mounts under /kaggle/input/):
  study-checkpoints/*.pt
  study-data-bundle/opencas_data/{images,labels}/..., endovis_data/{images,labels}/...,
    per_instrument_boxes_opencas.json, per_instrument_boxes_endovis.json,
    inference_task_manifest.json

Output: /kaggle/working/sensitivity_results.json (one record per task, matching
inference_task_manifest.json's task_id)
"""
import os
import json
import glob
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

import cv2
import numpy as np
from ultralytics import YOLO

INPUT_ROOT = "/kaggle/input"
WORKING = "/kaggle/working"


def find_input_dirs(name_fragment):
    available = os.listdir(INPUT_ROOT)
    print(f"Looking for '{name_fragment}' among: {available}")
    matches = [os.path.join(INPUT_ROOT, d) for d in available if name_fragment in d]
    if not matches:
        raise FileNotFoundError(f"No input dataset matching '{name_fragment}' under {INPUT_ROOT}")
    return matches


def find_input_dir(name_fragment):
    return find_input_dirs(name_fragment)[0]


CKPT_DIRS = find_input_dirs("checkpoint")
BUNDLE_DIR = find_input_dir("bundle")


def find_checkpoint(filename):
    for d in CKPT_DIRS:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None

DATA_ROOTS = {
    "opencas": os.path.join(BUNDLE_DIR, "opencas_data"),
    "endovis": os.path.join(BUNDLE_DIR, "endovis_data"),
}

PER_INSTRUMENT = {
    "opencas": json.load(open(os.path.join(BUNDLE_DIR, "per_instrument_boxes_opencas.json"))),
    "endovis": json.load(open(os.path.join(BUNDLE_DIR, "per_instrument_boxes_endovis.json"))),
}

PROGRESS_PATH = os.path.join(WORKING, "sensitivity_progress.json")
OUTPUT_PATH = os.path.join(WORKING, "sensitivity_results.json")


def load_gt_merged(label_path, w, h):
    with open(label_path) as f:
        _, x, y, bw, bh = map(float, f.readline().split())
    return np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])


def iou_xyxy(box1, box2):
    x1 = max(float(box1[0]), float(box2[0])); y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2])); y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def run_task(model, task):
    dataset = task["eval_dataset"]
    data_root = DATA_ROOTS[dataset]
    inst_boxes = PER_INSTRUMENT[dataset]

    records = []
    for img_ref in task["images"]:
        fname, seq = img_ref["filename"], img_ref["sequence"]
        img_path = os.path.join(data_root, "images", seq, fname)
        lbl_path = os.path.join(data_root, "labels", seq, fname.rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_merged = load_gt_merged(lbl_path, w, h)

        res = model.predict(img, conf=0.001, verbose=False)
        if len(res[0].boxes) > 0:
            idx = int(res[0].boxes.conf.argmax())
            conf = float(res[0].boxes.conf.cpu().numpy()[idx])
            box = res[0].boxes.xyxy.cpu().numpy()[idx].tolist()
        else:
            conf, box = 0.0, None

        if box is not None:
            merged_iou = iou_xyxy(box, gt_merged)
            inst_entry = inst_boxes.get(fname)
            if inst_entry and inst_entry["boxes"]:
                any_inst_iou = max(iou_xyxy(box, b) for b in inst_entry["boxes"])
            else:
                any_inst_iou = merged_iou
            area_frac = ((box[2] - box[0]) * (box[3] - box[1])) / (w * h)
        else:
            merged_iou, any_inst_iou, area_frac = 0.0, 0.0, 0.0

        records.append({
            "filename": fname, "sequence": seq, "confidence": conf, "box": box,
            "image_w": w, "image_h": h, "merged_iou": merged_iou,
            "any_instrument_iou": any_inst_iou, "pred_area_frac": area_frac,
        })
    return records


def main():
    tasks = json.load(open(os.path.join(BUNDLE_DIR, "inference_task_manifest.json")))

    done = {}
    if os.path.exists(PROGRESS_PATH):
        done = json.load(open(PROGRESS_PATH))
        print(f"Resuming: {len(done)} tasks already done")

    for i, task in enumerate(tasks):
        tid = str(task["task_id"])
        if tid in done:
            continue
        ckpt_path = find_checkpoint(task["checkpoint_filename"])
        if ckpt_path is None:
            print(f"MISSING checkpoint: {task['checkpoint_filename']}")
            done[tid] = {"error": "missing_checkpoint"}
            continue
        model = YOLO(ckpt_path)
        records = run_task(model, task)
        done[tid] = {
            "kind": task["kind"], "dataset": task["dataset"],
            "held_out_sequence": task["held_out_sequence"], "seed": task["seed"],
            "label_smoothing_lambda": task["label_smoothing_lambda"], "arch": task["arch"],
            "eval_dataset": task["eval_dataset"], "predictions": records,
        }

        if (i + 1) % 20 == 0:
            with open(PROGRESS_PATH, "w") as f:
                json.dump(done, f)
            print(f"Progress: {i + 1}/{len(tasks)} tasks done")

    with open(PROGRESS_PATH, "w") as f:
        json.dump(done, f)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(done, f)
    print(f"DONE: {len(done)}/{len(tasks)} tasks written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
