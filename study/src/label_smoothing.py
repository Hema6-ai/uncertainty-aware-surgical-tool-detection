"""Real label-smoothing patch for Ultralytics YOLOv8 detection training.

Phase 0(a) fix: the installed Ultralytics version (8.4.56) has `label_smoothing` in its
`removed_keys` set (ultralytics/cfg/__init__.py L494) -- passing it to `.train()` triggers
a silent deprecation-drop, so it was never applied in the original notebook's training runs.

This patches the classification-target tensor directly inside `v8DetectionLoss`, which is
the only mechanism that actually reaches the BCE loss.

CORRECTED after a real Kaggle run surfaced the bug: a first version smoothed EVERY anchor
via `target*(1-2*lambda)+lambda`, including the thousands of true-background anchors per
image that TaskAlignedAssigner correctly leaves at target_score=0. That floors every
background anchor's target at `lambda` instead of 0, and because `loss[1]` is normalised by
`target_scores_sum` (the sum of only the few genuinely-positive targets), the BCE numerator
exploded (observed cls_loss ~150-250 vs. ~3-4 unsmoothed) and training collapsed into a
saturated, lambda-value-insensitive regime for any lambda>0 (0.05/0.1/0.2 converged to
bit-identical weights -- see study/kaggle/train_kernel/smoke_output3 logs).

Fix: only smooth anchors TaskAlignedAssigner actually assigned a positive target to (the
standard convention for label smoothing in dense/anchor-based detectors -- see e.g. the
treatment in RetinaNet-style focal-loss variants). Background anchors stay exactly 0.

    smoothed = target * (1 - lambda) + lambda   where target > 0
    smoothed = target                            where target == 0 (unchanged)
"""
import torch
from ultralytics.utils.loss import v8DetectionLoss

_ORIGINAL_METHOD = v8DetectionLoss.get_assigned_targets_and_loss
_PATCHED = False
_CURRENT_LAMBDA = 0.0  # module-level: avoids depending on Ultralytics' internal, version-
                        # specific lazy-caching of the criterion instance.
LAST_SMOOTHED_TARGETS = None
LAST_RAW_TARGETS = None


def _smoothed_get_assigned_targets_and_loss(self, preds, batch):
    """Drop-in replacement for v8DetectionLoss.get_assigned_targets_and_loss with label
    smoothing applied to target_scores immediately before the BCE call. Identical to the
    original method otherwise (see ultralytics/utils/loss.py L398-460, this ultralytics
    version)."""
    from ultralytics.utils.tal import make_anchors

    loss = torch.zeros(3, device=self.device)
    pred_distri, pred_scores = (
        preds["boxes"].permute(0, 2, 1).contiguous(),
        preds["scores"].permute(0, 2, 1).contiguous(),
    )
    anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

    dtype = pred_scores.dtype
    batch_size = pred_scores.shape[0]
    imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

    targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
    targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
    gt_labels, gt_bboxes = targets.split((1, 4), 2)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

    pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

    _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
        pred_scores.detach().sigmoid(),
        (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
        anchor_points * stride_tensor,
        gt_labels,
        gt_bboxes,
        mask_gt,
    )

    target_scores_sum = max(target_scores.sum(), 1)

    # --- label smoothing (the actual fix) ---
    global LAST_SMOOTHED_TARGETS, LAST_RAW_TARGETS
    lam = _CURRENT_LAMBDA
    target_scores_for_bce = target_scores.to(dtype)
    if lam > 0:
        positive = target_scores_for_bce > 0
        smoothed_positive = target_scores_for_bce * (1.0 - lam) + lam
        target_scores_for_bce = torch.where(positive, smoothed_positive, target_scores_for_bce)
        # expose for the unit test / sanity check, without affecting training
        LAST_SMOOTHED_TARGETS = target_scores_for_bce.detach().clone()
        LAST_RAW_TARGETS = target_scores.detach().clone()

    bce_loss = self.bce(pred_scores, target_scores_for_bce)
    if self.class_weights is not None:
        bce_loss *= self.class_weights
    loss[1] = bce_loss.sum() / target_scores_sum

    if fg_mask.sum():
        loss[0], loss[2] = self.bbox_loss(
            pred_distri, pred_bboxes, anchor_points,
            target_bboxes / stride_tensor, target_scores, target_scores_sum,
            fg_mask, imgsz, stride_tensor,
        )

    loss[0] *= self.hyp.box
    loss[1] *= self.hyp.cls
    loss[2] *= self.hyp.dfl
    return (
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
        loss,
        loss.detach(),
    )


def apply_label_smoothing_patch():
    """Install the patch globally on the v8DetectionLoss class (idempotent)."""
    global _PATCHED
    if not _PATCHED:
        v8DetectionLoss.get_assigned_targets_and_loss = _smoothed_get_assigned_targets_and_loss
        _PATCHED = True


def remove_label_smoothing_patch():
    """Restore the original, unpatched method (used for the 'no label smoothing' arm)."""
    global _PATCHED
    v8DetectionLoss.get_assigned_targets_and_loss = _ORIGINAL_METHOD
    _PATCHED = False


def set_label_smoothing(lam: float):
    """Set the module-level smoothing lambda used by every v8DetectionLoss instance created
    after apply_label_smoothing_patch(). lam=0.0 disables smoothing (classic hard targets)."""
    global _CURRENT_LAMBDA
    _CURRENT_LAMBDA = lam
