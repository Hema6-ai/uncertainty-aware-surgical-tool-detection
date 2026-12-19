"""Metrics module -- computes everything in PREREG.md's primary/secondary metrics list
from raw (confidence, IoU) pairs. No forced relabeling of low-confidence predictions as
"failures," no threshold search against the data being reported on.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def error_detection_auroc(confidences, ious, iou_thresh=0.5):
    """Primary metric: can raw confidence rank correct (IoU>=thresh) above incorrect?"""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    labels_correct = (ious >= iou_thresh).astype(int)
    if labels_correct.sum() == 0 or labels_correct.sum() == len(labels_correct):
        return None  # degenerate, undefined -- report as such, don't fudge
    return float(roc_auc_score(labels_correct, confidences))


def error_detection_aupr(confidences, ious, iou_thresh=0.5):
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    labels_correct = (ious >= iou_thresh).astype(int)
    if labels_correct.sum() == 0 or labels_correct.sum() == len(labels_correct):
        return None
    return float(average_precision_score(labels_correct, confidences))


def average_precision_at_iou(confidences, ious, iou_thresh=0.5):
    """'mAP' in this study's single-highest-confidence-box-per-image evaluation convention
    (collect_raw_predictions keeps exactly one predicted box per image, matching the
    single-instrument-box-per-frame annotation convention -- there is no multi-object NMS
    or per-class averaging to do, since every image has exactly one GT box and one
    candidate box). Under that convention, "AP at this IoU threshold" collapses exactly to
    ranking confidence against the binary IoU>=thresh label -- i.e. this IS
    error_detection_aupr, just named for its mAP-table role. Kept as a separate name (not an
    alias) so a reader of the results CSV sees "map50" rather than needing to know this
    equivalence; the one implementation lives in error_detection_aupr to avoid duplicating
    logic that could drift out of sync."""
    return error_detection_aupr(confidences, ious, iou_thresh=iou_thresh)


def map_50_95(confidences, ious):
    """Mean AP over the standard COCO IoU thresholds 0.50:0.05:0.95 (10 thresholds), in this
    study's single-box-per-image convention (see average_precision_at_iou). None at a given
    threshold (degenerate: every image correct or every image wrong at that threshold) is
    excluded from the mean rather than treated as 0 -- reported alongside the count of how
    many of the 10 thresholds were non-degenerate."""
    thresholds = [0.50 + 0.05 * i for i in range(10)]
    aps = [average_precision_at_iou(confidences, ious, iou_thresh=t) for t in thresholds]
    valid = [a for a in aps if a is not None]
    mean_ap = float(np.mean(valid)) if valid else None
    return mean_ap, len(valid)


def risk_coverage_curve(confidences, ious, iou_thresh=0.5, n_points=200):
    """Selective risk vs. coverage: sort by confidence descending, sweep the fraction of
    images 'kept' (highest-confidence first), compute error rate among kept at each point.
    Returns (coverages, risks) plus AURC (trapezoidal integral of risk over coverage)."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    n = len(confidences)
    order = np.argsort(-confidences)  # highest confidence first
    errors_sorted = (ious[order] < iou_thresh).astype(float)
    cum_errors = np.cumsum(errors_sorted)
    coverages = np.arange(1, n + 1) / n
    risks = cum_errors / np.arange(1, n + 1)
    aurc = float(np.trapz(risks, coverages))
    return coverages.tolist(), risks.tolist(), aurc


def selective_risk_at_coverage(confidences, ious, coverage, iou_thresh=0.5):
    """Risk (error rate among the top-`coverage`-fraction most confident predictions)."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    n = len(confidences)
    k = max(1, int(round(coverage * n)))
    order = np.argsort(-confidences)[:k]
    errors = (ious[order] < iou_thresh).astype(float)
    return float(errors.mean())


def detection_aware_ece(confidences, ious, iou_thresh=0.5, n_bins=10):
    """ECE binned on raw confidence (no threshold gating). Standard equal-width binning."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    correct = (ious >= iou_thresh).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confidences)
    ece = 0.0
    bin_report = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi) if i < n_bins - 1 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        gap = abs(bin_acc - bin_conf)
        ece += (mask.sum() / n) * gap
        bin_report.append({"bin": [float(lo), float(hi)], "n": int(mask.sum()),
                            "mean_conf": float(bin_conf), "accuracy": float(bin_acc)})
    return float(ece), bin_report


def brier_score(confidences, ious, iou_thresh=0.5):
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    correct = (ious >= iou_thresh).astype(float)
    return float(np.mean((confidences - correct) ** 2))


def confident_wrong_rate(confidences, ious, tau, iou_thresh=0.5):
    """Fraction of ALL predictions with confidence>=tau AND IoU<iou_thresh -- the
    dangerous case: the system would have acted on it without flagging, but it's wrong."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    n = len(confidences)
    mask = (confidences >= tau) & (ious < iou_thresh)
    return float(mask.sum() / n), int(mask.sum())


def precision_recall_at_tau(confidences, ious, tau, iou_thresh=0.5):
    """Standard precision/recall treating confidence>=tau as 'accepted' and IoU>=thresh as
    correct. Unlike the old notebook, this does NOT force below-tau predictions' IoU to be
    reinterpreted -- it simply reports what fraction of accepted predictions are correct
    (precision) and what fraction of all images get a correct+accepted prediction (recall)."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    accepted = confidences >= tau
    n_accepted = int(accepted.sum())
    if n_accepted == 0:
        precision = None
    else:
        precision = float((ious[accepted] >= iou_thresh).sum() / n_accepted)
    recall = float(((accepted) & (ious >= iou_thresh)).sum() / len(confidences))
    return precision, recall, n_accepted


def pick_tau_on_trainval(confidences, ious, candidate_taus=None, objective="youden"):
    """Choose tau using ONLY train/val data (caller is responsible for ensuring this array
    excludes the held-out test sequence). Uses Youden's J statistic (TPR-FPR) at each
    candidate threshold on raw (not forced-relabeled) correctness -- a principled selection
    rule that does not require explicit target-chasing or grid-searching for AUC=1."""
    confidences = np.asarray(confidences)
    ious = np.asarray(ious)
    correct = (ious >= 0.5).astype(int)
    if candidate_taus is None:
        candidate_taus = np.unique(np.round(confidences, 3))
    best_j, best_tau = -1, float(np.median(confidences)) if len(confidences) else 0.3
    for t in candidate_taus:
        accepted = confidences >= t
        if accepted.sum() == 0 or accepted.sum() == len(accepted):
            continue
        tp = ((accepted) & (correct == 1)).sum()
        fn = ((~accepted) & (correct == 1)).sum()
        fp = ((accepted) & (correct == 0)).sum()
        tn = ((~accepted) & (correct == 0)).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        j = tpr - fpr
        if j > best_j:
            best_j, best_tau = j, float(t)
    return best_tau, best_j
