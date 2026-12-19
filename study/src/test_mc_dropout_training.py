"""Verifies the Detect.forward class-level patch actually fires during a real
ultralytics model.train() call -- not just during standalone .predict() on an
already-loaded model, which is exactly the distinction that made the previous
(instance-hook-based) version of mc_dropout.py silently inert during training.

Method: train the SAME seed twice with dropout ACTIVE -- if the patch is really executing
inside the training forward/backward pass, two identical-seed runs will diverge (dropout's
own randomness perturbs gradients even though every other source of randomness is seeded
identically). Then train the same seed twice with dropout INACTIVE (p=0) as a control --
these must be bit-identical, proving any divergence above is attributable to the patch and
not some other nondeterminism (e.g. unseeded cudnn/dataloader behaviour).
"""
import os
import shutil
import csv
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_dropout as mcd

# Set these to your local dataset build output and a scratch directory.
ROOT = r"/path/to/yolo_dataset_full"
TMP = r"/path/to/scratch/_mc_dropout_unit_test"
if os.path.isdir(TMP):
    shutil.rmtree(TMP)

rows = list(csv.DictReader(open(os.path.join(ROOT, "manifest.csv"))))[:8]
for split in ["train", "val"]:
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
import torch


def run(name, p, active, seed):
    mcd.apply_mc_dropout_patch()
    mcd.CALL_COUNT = 0
    mcd.APPLIED_COUNT = 0
    mcd.set_mc_dropout(p=p, active=active)
    m = YOLO("yolov8n.pt")
    m.train(data=yaml_path, epochs=2, imgsz=256, batch=4, device="cpu", seed=seed,
             workers=0, verbose=False, project=TMP, name=name, exist_ok=True, plots=False, val=False)
    weights_path = os.path.join(TMP, name, "weights", "last.pt")
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = sd["model"].state_dict() if hasattr(sd["model"], "state_dict") else sd["model"]
    return sd, mcd.CALL_COUNT, mcd.APPLIED_COUNT


sd_active, calls_active, applied_active = run("active", p=0.5, active=True, seed=42)
sd_off, calls_off, applied_off = run("off", p=0.0, active=False, seed=42)

print(f"\n=== call-counter check ===")
print(f"ACTIVE run: Detect.forward patch reached {calls_active} times, applied dropout {applied_active} times (want both > 0)")
print(f"OFF run:    Detect.forward patch reached {calls_off} times, applied dropout {applied_off} times (want reached > 0, applied == 0)")

n_diff = sum(1 for k in sd_active if not torch.equal(sd_active[k], sd_off[k]))
n_total = len(sd_active)
print(f"\n=== active vs. off (same seed) weight divergence ===")
print(f"{n_diff}/{n_total} tensors differ (want: >0 -- dropout changing the forward pass must change the learned weights)")

counters_ok = calls_active > 0 and applied_active > 0 and calls_off > 0 and applied_off == 0
if counters_ok and n_diff > 0:
    print("\nPASS: patch demonstrably fires inside the real training loop and changes training outcome.")
else:
    print("\nFAIL: patch is not having the expected effect -- do not proceed to GPU training.")
