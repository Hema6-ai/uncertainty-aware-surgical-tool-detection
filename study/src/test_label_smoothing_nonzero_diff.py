"""Follow-up to test_label_smoothing.py: that test only ever compared lambda=0 vs
lambda=0.1. It never checked whether two DIFFERENT NONZERO lambdas actually produce
different smoothed targets from each other -- which is exactly the gap that let a real
bug (lam=0.05/0.1/0.2 training to bit-identical final weights on Kaggle) through.
"""
import os, shutil, csv, sys
sys.path.insert(0, os.path.dirname(__file__))
import label_smoothing as ls

# Set these to your local dataset build output and a scratch directory.
ROOT = r"/path/to/yolo_dataset_full"
TMP = r"/path/to/scratch/_ls_unit_test_nonzero"
if os.path.isdir(TMP):
    shutil.rmtree(TMP)

rows = list(csv.DictReader(open(os.path.join(ROOT, "manifest.csv"))))[:8]
for split, n in [("train", 4), ("val", 4)]:
    for sub in ["images", "labels"]:
        os.makedirs(os.path.join(TMP, sub, split), exist_ok=True)
for i, r in enumerate(rows):
    split = "train" if i < 4 else "val"
    shutil.copy(os.path.join(ROOT, r["image_path"]), os.path.join(TMP, "images", split, r["filename"]))
    shutil.copy(os.path.join(ROOT, r["label_path"]), os.path.join(TMP, "labels", split, r["filename"].replace(".png", ".txt")))

yaml_path = os.path.join(TMP, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(f"path: {TMP}\ntrain: images/train\nval: images/val\nnames:\n  0: instrument\n")

from ultralytics import YOLO

def run_one_epoch(lam, name):
    ls.apply_label_smoothing_patch()
    ls.set_label_smoothing(lam)
    ls.LAST_SMOOTHED_TARGETS = None
    ls.LAST_RAW_TARGETS = None
    m = YOLO("yolov8n.pt")
    m.train(data=yaml_path, epochs=1, imgsz=256, batch=4, device="cpu",
             workers=0, verbose=False, project=TMP, name=name, exist_ok=True, plots=False, val=False)
    return ls.LAST_RAW_TARGETS.clone(), ls.LAST_SMOOTHED_TARGETS.clone()

raw_05, smoothed_05 = run_one_epoch(0.05, "lam_05")
raw_10, smoothed_10 = run_one_epoch(0.1, "lam_10")
raw_20, smoothed_20 = run_one_epoch(0.2, "lam_20")

print("\n=== cross-lambda comparison ===")
print("smoothed_05 == smoothed_10:", bool((smoothed_05 == smoothed_10).all()))
print("smoothed_10 == smoothed_20:", bool((smoothed_10 == smoothed_20).all()))
print("smoothed_05 max:", smoothed_05.max().item(), "min nonzero-ish:", smoothed_05[smoothed_05 > 0].min().item() if (smoothed_05 > 0).any() else float("nan"))
print("smoothed_10 max:", smoothed_10.max().item())
print("smoothed_20 max:", smoothed_20.max().item())
print("_CURRENT_LAMBDA after all calls:", ls._CURRENT_LAMBDA)
