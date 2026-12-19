"""Runs on Kaggle GPU. Any-instrument re-scoring for the 24 of 46 pre-specified comparisons
that the native/cross-dataset grid (run_instrument_sensitivity_kaggle.py) doesn't cover:
perturbations (severity 3, all lambda), TTA (all lambda), temperature-scaling (needs inner_val
any-instrument IoU to refit T), and MC-Dropout (clean-pass box only). See
study/src/run_gapfill_sensitivity_local_cpu.py (this repo's local-CPU twin, identical logic)
for the full design rationale -- this file exists only because the local CPU estimate was
~27-28 hours and GPU should be dramatically faster for the same ~372k image-inferences.

No new training. Every checkpoint is one already-archived from the original study (480 native
+ 60 MC-Dropout). Every image list (held-out test set for perturbations/TTA, inner_val set for
temperature scaling) is read from manifests/result files already produced by the original
study -- never re-derived here.

Progress checkpointed every 20 completed (checkpoint, job-type) units to
/kaggle/working/gapfill_sensitivity_progress.json for safe resume across session restarts.

Known caveat (disclosed, not hidden): perturbations.py's Noise perturbation draws from
np.random.normal; this script seeds it deterministically per-image (hash of filename) for
internal reproducibility, but the specific noise realization will not bit-match the original
study's already-published Noise numbers -- only be a statistically equivalent fresh draw.

Inputs (expected as Kaggle dataset mounts under /kaggle/input/):
  *checkpoint*/*.pt                         (480 native checkpoints)
  *bundle*/opencas_data, endovis_data, per_instrument_boxes_*.json, inference_task_manifest.json
  *extra*/mcdropout_checkpoints/*.pt        (60 MC-Dropout checkpoints)
  *extra*/mcdropout_results/result_mcdropout_*.json
  *extra*/innerval/innerval_*.json

Output: /kaggle/working/gapfill_sensitivity_results.json
"""
import os
import re
import sys
import glob
import json
import time
import gc
import hashlib
import subprocess

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

import cv2
import numpy as np
from ultralytics import YOLO

INPUT_ROOT = "/kaggle/input"
WORKING = "/kaggle/working"

SEVERITIES = [1, 2, 3]


def blur(img, severity):
    k = {1: 7, 2: 15, 3: 25}[severity]
    return cv2.GaussianBlur(img, (k, k), 0)


def noise(img, severity):
    sigma = {1: 10, 2: 25, 3: 45}[severity]
    n = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)


def occlusion(img, severity):
    frac = {1: 0.10, 2: 0.25, 3: 0.40}[severity]
    h, w = img.shape[:2]
    side = int((frac ** 0.5) * min(h, w))
    out = img.copy()
    y0, x0 = (h - side) // 2, (w - side) // 2
    out[y0:y0 + side, x0:x0 + side] = 0
    return out


def illumination(img, severity):
    alpha, beta = {1: (1.3, 20), 2: (1.8, 60), 3: (2.4, 100)}[severity]
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def smoke(img, severity):
    blend = {1: 0.20, 2: 0.40, 3: 0.60}[severity]
    white = np.ones_like(img) * 255
    return cv2.addWeighted(img, 1 - blend, white, blend, 0)


def motion_blur(img, severity):
    k = {1: 7, 2: 15, 3: 25}[severity]
    ker = np.zeros((k, k))
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


PERTURBATIONS = {
    "Blur": blur, "Noise": noise, "Occlusion": occlusion,
    "Illumination": illumination, "Smoke": smoke, "MotionBlur": motion_blur,
}


def _candidate_roots():
    roots = [INPUT_ROOT]
    datasets_root = os.path.join(INPUT_ROOT, "datasets")
    if os.path.isdir(datasets_root):
        for owner in os.listdir(datasets_root):
            owner_path = os.path.join(datasets_root, owner)
            if os.path.isdir(owner_path):
                roots.append(owner_path)
    models_root = os.path.join(INPUT_ROOT, "models")
    if os.path.isdir(models_root):
        for owner in os.listdir(models_root):
            owner_path = os.path.join(models_root, owner)
            if os.path.isdir(owner_path):
                roots.append(owner_path)
    return roots


def find_input_dirs(name_fragment):
    seen = {}
    for root in _candidate_roots():
        for d in os.listdir(root):
            if name_fragment in d:
                seen[d] = os.path.join(root, d)
    if not seen:
        tree = {r: os.listdir(r) for r in _candidate_roots()}
        raise FileNotFoundError(f"No input dataset matching '{name_fragment}' under {INPUT_ROOT}: {tree}")
    return list(seen.values())


def find_input_dir(name_fragment):
    return find_input_dirs(name_fragment)[0]


CKPT_DIRS = find_input_dirs("checkpoint")
BUNDLE_DIR = find_input_dir("bundle")
EXTRA_DIR = find_input_dir("extra")

DATA_ROOTS = {
    "opencas": os.path.join(BUNDLE_DIR, "opencas_data"),
    "endovis": os.path.join(BUNDLE_DIR, "endovis_data"),
}
PER_INSTRUMENT = {
    "opencas": json.load(open(os.path.join(BUNDLE_DIR, "per_instrument_boxes_opencas.json"))),
    "endovis": json.load(open(os.path.join(BUNDLE_DIR, "per_instrument_boxes_endovis.json"))),
}
MANIFEST_PATH = os.path.join(BUNDLE_DIR, "inference_task_manifest.json")
MCD_CKPT_DIR = os.path.join(EXTRA_DIR, "mcdropout_checkpoints")
MCD_RESULTS_DIR = os.path.join(EXTRA_DIR, "mcdropout_results")
INNERVAL_DIR = os.path.join(EXTRA_DIR, "innerval")

PROGRESS_PATH = os.path.join(WORKING, "gapfill_sensitivity_progress.json")
OUTPUT_PATH = os.path.join(WORKING, "gapfill_sensitivity_results.json")

RESULT_PATTERN = re.compile(r"^result_(opencas|endovis)_(.+?)_seed(\d+)_lam([\d.]+)_(yolov8[sm])\.json$")
MCD_RESULT_PATTERN = re.compile(r"^result_mcdropout_(opencas|endovis)_(.+?)_seed(\d+)_(yolov8[sm])\.json$")


def find_checkpoint(filename):
    for d in CKPT_DIRS:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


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


def any_instrument_iou_for(dataset, fname, box):
    inst_entry = PER_INSTRUMENT[dataset].get(fname)
    if inst_entry and inst_entry["boxes"]:
        return max(iou_xyxy(box, b) for b in inst_entry["boxes"])
    return None


def hflip_box(box, w):
    x1, y1, x2, y2 = box
    return [w - x2, y1, w - x1, y2]


def predict_box(model, img):
    res = model.predict(img, conf=0.001, verbose=False)
    if len(res[0].boxes) == 0:
        return 0.0, None
    idx = int(res[0].boxes.conf.argmax())
    conf = float(res[0].boxes.conf.cpu().numpy()[idx])
    box = res[0].boxes.xyxy.cpu().numpy()[idx].tolist()
    return conf, box


def score_prediction(dataset, fname, box, w, h, gt_merged_frame, hflip_w=None):
    merged_iou = iou_xyxy(box, gt_merged_frame)
    if hflip_w is None:
        any_iou = any_instrument_iou_for(dataset, fname, box)
    else:
        inst_entry = PER_INSTRUMENT[dataset].get(fname)
        if inst_entry and inst_entry["boxes"]:
            any_iou = max(iou_xyxy(box, hflip_box(b, hflip_w)) for b in inst_entry["boxes"])
        else:
            any_iou = None
    if any_iou is None:
        any_iou = merged_iou
    area_frac = ((box[2] - box[0]) * (box[3] - box[1])) / (w * h)
    return merged_iou, any_iou, area_frac


def run_perturbations(model, dataset, images, data_root):
    out = {}
    for name, fn in PERTURBATIONS.items():
        recs = []
        for img_ref in images:
            fname, seq = img_ref["filename"], img_ref["sequence"]
            img_path = os.path.join(data_root, "images", seq, fname)
            lbl_path = os.path.join(data_root, "labels", seq, fname.rsplit(".", 1)[0] + ".txt")
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            gt_merged = load_gt_merged(lbl_path, w, h)
            if name == "Noise":
                seed = int(hashlib.sha256(fname.encode()).hexdigest()[:8], 16) % (2 ** 31)
                np.random.seed(seed)
            pimg = fn(img, 3)
            conf, box = predict_box(model, pimg)
            if box is None:
                recs.append({"filename": fname, "sequence": seq, "confidence": conf,
                              "box": None, "merged_iou": 0.0, "any_instrument_iou": 0.0})
                continue
            merged_iou, any_iou, area_frac = score_prediction(dataset, fname, box, w, h, gt_merged)
            recs.append({"filename": fname, "sequence": seq, "confidence": conf, "box": box,
                          "merged_iou": merged_iou, "any_instrument_iou": any_iou,
                          "pred_area_frac": area_frac})
        out[name] = recs
    return out


def tta_views(img):
    h, w = img.shape[:2]
    identity = lambda box: box
    return {
        "original": (img, identity, None),
        "hflip": (cv2.flip(img, 1), lambda b: hflip_box(b, w), w),
        "brighter": (cv2.convertScaleAbs(img, alpha=1.0, beta=30), identity, None),
        "darker": (cv2.convertScaleAbs(img, alpha=1.0, beta=-30), identity, None),
        "slight_blur": (cv2.GaussianBlur(img, (5, 5), 0), identity, None),
    }


def run_tta(model, dataset, images, data_root):
    out = []
    for img_ref in images:
        fname, seq = img_ref["filename"], img_ref["sequence"]
        img_path = os.path.join(data_root, "images", seq, fname)
        lbl_path = os.path.join(data_root, "labels", seq, fname.rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_merged = load_gt_merged(lbl_path, w, h)
        views = tta_views(img)
        per_view = {}
        for view_name, (vimg, gt_box_transform, hflip_w) in views.items():
            vgt = gt_box_transform(gt_merged)
            conf, box = predict_box(model, vimg)
            if box is None:
                per_view[view_name] = {"confidence": conf, "merged_iou": 0.0, "any_instrument_iou": 0.0}
                continue
            merged_iou, any_iou, _ = score_prediction(dataset, fname, box, w, h, vgt, hflip_w=hflip_w)
            per_view[view_name] = {"confidence": conf, "merged_iou": merged_iou, "any_instrument_iou": any_iou}
        confs = np.array([v["confidence"] for v in per_view.values()])
        out.append({
            "filename": fname, "sequence": seq, "views": per_view,
            "tta_mean_confidence": float(np.mean(confs)), "tta_variance": float(np.var(confs)),
            "original_merged_iou": per_view["original"]["merged_iou"],
            "original_any_instrument_iou": per_view["original"]["any_instrument_iou"],
        })
    return out


def run_tempcal_innerval(model, dataset, innerval_predictions, data_root):
    recs = []
    for p in innerval_predictions:
        fname, seq = p["filename"], p["sequence"]
        img_path = os.path.join(data_root, "images", seq, fname)
        lbl_path = os.path.join(data_root, "labels", seq, fname.rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_merged = load_gt_merged(lbl_path, w, h)
        conf, box = predict_box(model, img)
        if box is None:
            recs.append({"filename": fname, "sequence": seq, "confidence": conf,
                          "merged_iou": 0.0, "any_instrument_iou": 0.0,
                          "recorded_confidence": p["confidence"], "recorded_merged_iou": p["iou"]})
            continue
        merged_iou, any_iou, _ = score_prediction(dataset, fname, box, w, h, gt_merged)
        recs.append({"filename": fname, "sequence": seq, "confidence": conf,
                      "merged_iou": merged_iou, "any_instrument_iou": any_iou,
                      "recorded_confidence": p["confidence"], "recorded_merged_iou": p["iou"]})
    return recs


def run_mcdropout_clean(model, dataset, test_predictions, data_root):
    recs = []
    for p in test_predictions:
        fname, seq = p["filename"], p["sequence"]
        img_path = os.path.join(data_root, "images", seq, fname)
        lbl_path = os.path.join(data_root, "labels", seq, fname.rsplit(".", 1)[0] + ".txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_merged = load_gt_merged(lbl_path, w, h)
        conf, box = predict_box(model, img)
        if box is None:
            recs.append({"filename": fname, "sequence": seq, "clean_confidence": conf,
                          "merged_iou": 0.0, "any_instrument_iou": 0.0,
                          "mc_dropout_confidence": p["confidence"],
                          "recorded_clean_confidence": p.get("mc_dropout_clean_confidence"),
                          "recorded_merged_iou": p["iou"]})
            continue
        merged_iou, any_iou, _ = score_prediction(dataset, fname, box, w, h, gt_merged)
        recs.append({"filename": fname, "sequence": seq, "clean_confidence": conf,
                      "merged_iou": merged_iou, "any_instrument_iou": any_iou,
                      "mc_dropout_confidence": p["confidence"],
                      "recorded_clean_confidence": p.get("mc_dropout_clean_confidence"),
                      "recorded_merged_iou": p["iou"]})
    return recs


def build_jobs():
    mcdropout_jobs = []
    for path in sorted(glob.glob(os.path.join(MCD_RESULTS_DIR, "result_mcdropout_*.json"))):
        m = MCD_RESULT_PATTERN.match(os.path.basename(path))
        if not m:
            continue
        dataset, held_out, seed, arch = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        ckpt_path = os.path.join(MCD_CKPT_DIR, f"mcdropout_{dataset}_{held_out}_seed{seed}_{arch}.pt")
        mcdropout_jobs.append({"job_id": f"mcd:{os.path.basename(path)}", "kind": "mcdropout",
                      "dataset": dataset, "held_out_sequence": held_out, "seed": seed,
                      "label_smoothing_lambda": None, "arch": arch,
                      "checkpoint_path": ckpt_path, "result_path": path})

    native_tasks = [t for t in json.load(open(MANIFEST_PATH)) if t["kind"] == "native"]
    innerval_lookup = {}
    for path in glob.glob(os.path.join(INNERVAL_DIR, "innerval_*.json")):
        fname = os.path.basename(path)
        m = RESULT_PATTERN.match("result_" + fname[len("innerval_"):])
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), m.group(5))
        innerval_lookup[key] = path

    tempcal_jobs, tta_jobs, perturb_jobs = [], [], []
    for t in native_tasks:
        key = (t["dataset"], t["held_out_sequence"], t["seed"], t["label_smoothing_lambda"], t["arch"])
        ckpt_path = find_checkpoint(t["checkpoint_filename"])
        base = {"dataset": t["dataset"], "held_out_sequence": t["held_out_sequence"],
                "seed": t["seed"], "label_smoothing_lambda": t["label_smoothing_lambda"],
                "arch": t["arch"], "checkpoint_path": ckpt_path}

        iv_path = innerval_lookup.get(key)
        if iv_path is not None:
            tempcal_jobs.append({"job_id": f"temp:{t['task_id']}", "kind": "tempcal",
                          "innerval_path": iv_path, **base})
        tta_jobs.append({"job_id": f"tta:{t['task_id']}", "kind": "tta", "images": t["images"], **base})
        perturb_jobs.append({"job_id": f"pert:{t['task_id']}", "kind": "perturb", "images": t["images"], **base})

    return mcdropout_jobs + tempcal_jobs + tta_jobs + perturb_jobs


def main():
    jobs = build_jobs()
    print(f"Built {len(jobs)} jobs "
          f"({sum(1 for j in jobs if j['kind']=='perturb')} perturb, "
          f"{sum(1 for j in jobs if j['kind']=='tta')} tta, "
          f"{sum(1 for j in jobs if j['kind']=='tempcal')} tempcal, "
          f"{sum(1 for j in jobs if j['kind']=='mcdropout')} mcdropout)", flush=True)

    done = {}
    if os.path.exists(PROGRESS_PATH):
        done = json.load(open(PROGRESS_PATH))
        print(f"Resuming: {len(done)} jobs already done", flush=True)

    t_start = time.time()
    n_done_this_run = 0
    for i, job in enumerate(jobs):
        jid = job["job_id"]
        if jid in done:
            continue
        ckpt_path = job["checkpoint_path"]
        if ckpt_path is None or not os.path.exists(ckpt_path):
            done[jid] = {"error": "missing_checkpoint", "checkpoint_path": ckpt_path}
            continue

        dataset = job["dataset"]
        data_root = DATA_ROOTS[dataset]
        model = YOLO(ckpt_path)

        try:
            if job["kind"] == "perturb":
                result = {"perturbations": run_perturbations(model, dataset, job["images"], data_root)}
            elif job["kind"] == "tta":
                result = {"tta": run_tta(model, dataset, job["images"], data_root)}
            elif job["kind"] == "tempcal":
                iv = json.load(open(job["innerval_path"]))["inner_val_predictions"]
                result = {"inner_val": run_tempcal_innerval(model, dataset, iv, data_root)}
            elif job["kind"] == "mcdropout":
                tp = json.load(open(job["result_path"]))["test_predictions"]
                result = {"mc_dropout_clean": run_mcdropout_clean(model, dataset, tp, data_root)}
            else:
                result = {"error": f"unknown kind {job['kind']}"}
        finally:
            del model
            gc.collect()

        done[jid] = {
            "kind": job["kind"], "dataset": dataset,
            "held_out_sequence": job["held_out_sequence"], "seed": job["seed"],
            "label_smoothing_lambda": job["label_smoothing_lambda"], "arch": job["arch"],
            **result,
        }
        n_done_this_run += 1

        if n_done_this_run % 20 == 0:
            with open(PROGRESS_PATH, "w") as f:
                json.dump(done, f)
            elapsed = time.time() - t_start
            print(f"Progress: {len(done)}/{len(jobs)} jobs done, "
                  f"this-run elapsed={elapsed/3600:.2f}h", flush=True)

    with open(PROGRESS_PATH, "w") as f:
        json.dump(done, f)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(done, f)
    print(f"DONE: {len(done)}/{len(jobs)} jobs written to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
