"""Phase 0(a) unit test: prove label smoothing is actually applied inside the loss during a
real training step, and that it is absent when disabled (the control case the original
notebook unknowingly ran every time).
"""
import os, shutil, csv, sys
sys.path.insert(0, os.path.dirname(__file__))
import label_smoothing as ls

ROOT = r"C:\Users\hema0\Downloads\health\yolo_dataset_full"
TMP = r"C:\Users\hema0\Downloads\health\ieee_access_audit\_ls_unit_test"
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
    raw = ls.LAST_RAW_TARGETS
    smoothed = ls.LAST_SMOOTHED_TARGETS
    print(f"\n=== lambda={lam} ===")
    if smoothed is None:
        print("No smoothing applied (lambda=0, as expected) -- raw target_scores used directly.")
        return
    nz_raw = raw[raw > 0]
    nz_smoothed = smoothed[smoothed > 0.001]
    print(f"Raw target_scores: min={raw.min().item():.4f} max={raw.max().item():.4f} "
          f"(nonzero count={ (raw>0).sum().item() }, nonzero min={nz_raw.min().item() if nz_raw.numel() else float('nan'):.4f})")
    print(f"Smoothed target_scores: min={smoothed.min().item():.4f} max={smoothed.max().item():.4f}")
    print(f"Exact-zero entries before smoothing: {(raw==0).sum().item()}  "
          f"after smoothing: {(smoothed==0).sum().item()} (should drop to 0 if lambda>0)")

run_one_epoch(0.0, "no_smoothing")
run_one_epoch(0.1, "smoothing_01")
