import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ultralytics import YOLO
from mc_dropout import install_mc_dropout

m = YOLO("yolov8n.pt")
hook, handle = install_mc_dropout(m, p=0.3)

img = (np.random.rand(640, 640, 3) * 255).astype("uint8")

confs = []
for i in range(8):
    res = m.predict(img, conf=0.001, verbose=False)
    c = float(res[0].boxes.conf.max().cpu().numpy()) if len(res[0].boxes) > 0 else 0.0
    confs.append(c)

print("Confidences across 8 stochastic forward passes (dropout active):", confs)
print("Variance:", float(np.var(confs)))

hook.active = False
confs_off = []
for i in range(4):
    res = m.predict(img, conf=0.001, verbose=False)
    c = float(res[0].boxes.conf.max().cpu().numpy()) if len(res[0].boxes) > 0 else 0.0
    confs_off.append(c)
print("Confidences with hook disabled (should be identical/deterministic):", confs_off)
print("Variance (hook off):", float(np.var(confs_off)))
