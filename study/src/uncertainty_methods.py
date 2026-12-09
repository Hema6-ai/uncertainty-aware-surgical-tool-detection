"""Post-hoc uncertainty methods, computed from saved (confidence, IoU) records of already-
trained checkpoints. No retraining needed for any of these (MC Dropout is the exception --
that needs a real architecture change, see mc_dropout.py).
"""
import numpy as np
from scipy.optimize import minimize_scalar


# ---------- Temperature scaling ----------
# YOLOv8's head outputs objectness*class confidence already passed through sigmoid in the
# normal inference path. To temperature-scale properly we need the pre-sigmoid logit; since
# Ultralytics doesn't expose that directly from `model.predict`, we recover it by inverting
# the sigmoid on the raw confidence (valid for confidences in (0,1), which all real outputs
# are) and divide by T before re-applying sigmoid. Fit on held-in (train/val) data only.

def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_temperature(confidences, ious, iou_thresh=0.5):
    """Fit scalar T minimizing NLL of (sigmoid(logit(conf)/T)) against correctness labels.
    Must be called with train/val-only data (never the held-out test sequence)."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    labels = (ious >= iou_thresh).astype(float)
    logits = _logit(confidences)

    def nll(T):
        T = max(T, 1e-3)
        p = _sigmoid(logits / T)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(res.x)


def apply_temperature(confidences, T):
    confidences = np.asarray(confidences)
    return _sigmoid(_logit(confidences) / T)


# ---------- Deep ensemble ----------

def ensemble_mean_confidence(per_seed_confidences):
    """per_seed_confidences: list of arrays (one per seed), same image order, same length."""
    return np.mean(np.stack(per_seed_confidences, axis=0), axis=0)


def ensemble_disagreement(per_seed_ious_or_boxes):
    """Variance across seeds as a second, orthogonal uncertainty signal (distinct from mean
    confidence) -- high variance means the ensemble members disagree, regardless of mean."""
    stacked = np.stack(per_seed_ious_or_boxes, axis=0)
    return np.var(stacked, axis=0)


# ---------- Test-time augmentation (TTA) variance ----------
# Caller runs the model on N augmented copies of each image (flip, small rotations, scale
# jitter) and passes the resulting per-image confidence arrays here.

def tta_variance(per_augmentation_confidences):
    stacked = np.stack(per_augmentation_confidences, axis=0)
    return np.var(stacked, axis=0), np.mean(stacked, axis=0)


# ---------- Split conformal / conformal risk control ----------
# Sequence-grouped calibration: nonconformity score = 1 - confidence (higher = more
# surprising/uncertain). Calibrate on train/val-fold data, report empirical coverage on the
# truly held-out test sequence.

def conformal_calibrate(cal_confidences, cal_ious, alpha=0.1, iou_thresh=0.5):
    """Standard split-conformal for a binary 'is this detection trustworthy' classifier.
    Nonconformity score for a CORRECT calibration example = 1 - confidence (want low score
    for confident-correct). Returns the (1-alpha) quantile threshold on correct examples'
    scores, which becomes the conformal confidence threshold at test time."""
    cal_confidences = np.asarray(cal_confidences)
    cal_ious = np.asarray(cal_ious)
    correct_mask = cal_ious >= iou_thresh
    if correct_mask.sum() == 0:
        return None
    scores = 1 - cal_confidences[correct_mask]
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    threshold_score = float(np.quantile(scores, q_level, method="higher"))
    tau_conformal = 1 - threshold_score
    return tau_conformal


def conformal_calibrate_mondrian(cal_confidences, cal_ious, cal_sequence_ids, alpha=0.1, iou_thresh=0.5):
    """Phase 5b item C: a sequence-aware (Mondrian / group-conditional) conformal variant,
    tried because PREREG's own undercoverage analysis attributes it to distribution shift
    BETWEEN the inner-val calibration sequences and the held-out test sequence -- pooling
    all training sequences' inner-val predictions into one global threshold (the baseline
    conformal_calibrate above) implicitly assumes they're exchangeable with each other, which
    may not hold if some training sequences are themselves easier/harder than others.

    Computes one conformal_calibrate threshold PER training sequence present in the
    calibration set, then takes the MAX (most conservative) across sequences as the single
    scalar threshold applied at test time -- protects against the worst-case training
    sequence rather than averaging it away, which should only ever raise coverage (a higher
    tau accepts fewer, more-confident predictions), the hypothesis being tested here. Falls
    back to the plain global threshold if there's only one training sequence in the
    calibration set (nothing to be "group-conditional" over) or if any group is too small to
    calibrate (conformal_calibrate returns None for it)."""
    cal_confidences = np.asarray(cal_confidences)
    cal_ious = np.asarray(cal_ious)
    cal_sequence_ids = np.asarray(cal_sequence_ids)
    groups = np.unique(cal_sequence_ids)
    if len(groups) <= 1:
        return conformal_calibrate(cal_confidences, cal_ious, alpha=alpha, iou_thresh=iou_thresh)
    per_group_taus = []
    for g in groups:
        mask = cal_sequence_ids == g
        tau_g = conformal_calibrate(cal_confidences[mask], cal_ious[mask], alpha=alpha, iou_thresh=iou_thresh)
        if tau_g is None:
            return None  # a group too small to calibrate -- don't silently drop it
        per_group_taus.append(tau_g)
    return max(per_group_taus)


def conformal_empirical_coverage(test_confidences, test_ious, tau_conformal, iou_thresh=0.5):
    """Among test predictions ACCEPTED by the conformal threshold, what fraction are
    actually correct? This is the empirical coverage to report against the nominal
    (1-alpha) target."""
    test_confidences = np.asarray(test_confidences)
    test_ious = np.asarray(test_ious)
    accepted = test_confidences >= tau_conformal
    if accepted.sum() == 0:
        return None, 0
    coverage = float((test_ious[accepted] >= iou_thresh).mean())
    return coverage, int(accepted.sum())
