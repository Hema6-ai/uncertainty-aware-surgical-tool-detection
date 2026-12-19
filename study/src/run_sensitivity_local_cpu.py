"""Local-CPU fallback for run_instrument_sensitivity_kaggle.py, started as a hedge while the
Kaggle GPU kernel is stuck queued far longer than any prior stall. Same logic, same output
schema (study/results/sensitivity_results.json), just reading straight from the local
study/kaggle_upload/{checkpoints_needed,data_bundle} directories instead of /kaggle/input.
Checkpoints progress every 10 tasks to study/results/sensitivity_progress_local.json so it can
be safely killed if the Kaggle run finishes first.
"""
import os
import json
import time
import gc

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
CKPT_DIR = os.path.join(ROOT, "kaggle_upload", "checkpoints_needed")
BUNDLE_DIR = os.path.join(ROOT, "kaggle_upload", "data_bundle")

DATA_ROOTS = {
    "opencas": os.path.join(BUNDLE_DIR, "opencas_data"),
    "endovis": os.path.join(BUNDLE_DIR, "endovis_data"),
}
PER_INSTRUMENT = {
    "opencas": json.load(open(os.path.join(BUNDLE_DIR, "per_instrument_boxes_opencas.json"))),
    "endovis": json.load(open(os.path.join(BUNDLE_DIR, "per_instrument_boxes_endovis.json"))),
}

PROGRESS_PATH = os.path.join(ROOT, "results", "sensitivity_progress_local.json")
OUTPUT_PATH = os.path.join(ROOT, "results", "sensitivity_results.json")
MANIFEST_PATH = os.path.join(ROOT, "results", "inference_task_manifest.json")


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
    tasks = json.load(open(MANIFEST_PATH))

    done = {}
    if os.path.exists(PROGRESS_PATH):
        done = json.load(open(PROGRESS_PATH))
        print(f"Resuming: {len(done)} tasks already done", flush=True)

    t_start = time.time()
    for i, task in enumerate(tasks):
        tid = str(task["task_id"])
        if tid in done:
            continue
        ckpt_path = os.path.join(CKPT_DIR, task["checkpoint_filename"])
        if not os.path.exists(ckpt_path):
            print(f"MISSING checkpoint: {task['checkpoint_filename']}", flush=True)
            done[tid] = {"error": "missing_checkpoint"}
            continue
        model = YOLO(ckpt_path)
        records = run_task(model, task)
        del model
        gc.collect()
        done[tid] = {
            "kind": task["kind"], "dataset": task["dataset"],
            "held_out_sequence": task["held_out_sequence"], "seed": task["seed"],
            "label_smoothing_lambda": task["label_smoothing_lambda"], "arch": task["arch"],
            "eval_dataset": task["eval_dataset"], "predictions": records,
        }

        if (i + 1) % 10 == 0:
            with open(PROGRESS_PATH, "w") as f:
                json.dump(done, f)
            elapsed = time.time() - t_start
            print(f"Progress: {i + 1}/{len(tasks)} tasks done, elapsed={elapsed/3600:.2f}h", flush=True)

    with open(PROGRESS_PATH, "w") as f:
        json.dump(done, f)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(done, f)
    print(f"DONE: {len(done)}/{len(tasks)} tasks written to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
