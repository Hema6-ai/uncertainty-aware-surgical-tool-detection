"""Real MC Dropout for YOLOv8 -- dropout applied to the feature maps immediately BEFORE the
Detect head, active during both training (so the network actually learns to be robust to
it, unlike the old notebook which injected dropout only at inference on a model that never
saw it during training) and at test time (sampled N times for the variance-based
uncertainty estimate).

CORRECTED after inspecting Ultralytics internals (8.4.56) before spending any GPU budget: an
earlier version of this file used an instance-level `register_forward_pre_hook` on the
Detect submodule of an already-constructed `ultralytics.YOLO` instance, installed BEFORE
calling `model.train()`. That hook would silently never fire during real training:
`YOLO.train()` -> `self.trainer.model = self.trainer.get_model(weights=self.model, ...)`,
and `DetectionTrainer.get_model()` (ultralytics/models/yolo/detect/train.py) always
constructs a BRAND NEW `DetectionModel(cfg, ...)` and copies in the state_dict via
`model.load(weights)` -- hooks live on the old module instance's `_forward_pre_hooks` dict,
which isn't part of the state_dict, so they don't carry over to the model object actually
used for the training loop. Same failure class as the original (pre-fix) label-smoothing
bug: a customization that looks installed but never actually executes during training.

Fix: patch `Detect.forward` at the CLASS level (identical strategy to
`label_smoothing.py`'s `v8DetectionLoss.get_assigned_targets_and_loss` patch, which already
had to solve this same "my change needs to survive model reconstruction" problem) so it
applies to whatever Detect instance Ultralytics builds internally, through training AND
eval. `torch.nn.functional.dropout` is still called with `training=True` unconditionally --
gated on our own `_ACTIVE` module-level flag, not on `self.training` -- so the same
stochastic behaviour is available both during the training loop and at test-time sampling.
"""
import torch
import torch.nn.functional as F
from ultralytics.nn.modules.head import Detect

_ORIGINAL_FORWARD = Detect.forward
_PATCHED = False
_P = 0.0
_ACTIVE = False
CALL_COUNT = 0          # total times _dropout_forward ran (patch installed and reached)
APPLIED_COUNT = 0        # times it actually applied dropout (_ACTIVE and _P > 0)


def _dropout_forward(self, x):
    global _P, _ACTIVE, CALL_COUNT, APPLIED_COUNT
    CALL_COUNT += 1
    if _ACTIVE and _P > 0:
        APPLIED_COUNT += 1
        x = [F.dropout(xi, p=_P, training=True) for xi in x]
    return _ORIGINAL_FORWARD(self, x)


def apply_mc_dropout_patch():
    """Install the patch globally on the Detect class (idempotent)."""
    global _PATCHED
    if not _PATCHED:
        Detect.forward = _dropout_forward
        _PATCHED = True


def remove_mc_dropout_patch():
    global _PATCHED
    Detect.forward = _ORIGINAL_FORWARD
    _PATCHED = False


def set_mc_dropout(p: float, active: bool):
    """p=0.0 or active=False -> identity (clean, deterministic forward pass)."""
    global _P, _ACTIVE
    _P = p
    _ACTIVE = active


def mc_dropout_predict(yolo_model, img, n_samples, p, conf=0.001):
    """Run n_samples stochastic forward passes (dropout active, p=p) on a single image.
    Self-contained: installs the patch if not already installed (idempotent), so this is
    safe to call from a fresh process that never trained with it active. Returns the list
    of (confidence, box) for the highest-confidence detection per sample."""
    apply_mc_dropout_patch()
    set_mc_dropout(p, active=True)
    samples = []
    for _ in range(n_samples):
        res = yolo_model.predict(img, conf=conf, verbose=False)
        if len(res[0].boxes) > 0:
            idx = int(res[0].boxes.conf.argmax())
            c = float(res[0].boxes.conf.cpu().numpy()[idx])
            box = res[0].boxes.xyxy.cpu().numpy()[idx]
        else:
            c, box = 0.0, None
        samples.append((c, box))
    set_mc_dropout(p, active=False)
    return samples
