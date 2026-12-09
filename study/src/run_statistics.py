"""PREREG.md 'Statistics (Phase 2/3)': paired comparisons across seeds/folds (Wilcoxon
signed-rank + paired bootstrap), effect sizes, confidence intervals resampled BY SEQUENCE
(not by image). Reads study/results/uncertainty_analysis.json (written by
run_uncertainty_analysis.py) -- no new computation on raw predictions, pure statistics over
already-computed per-run metrics.

Cluster bootstrap: the resampling unit is the held-out sequence, not the individual seed
observation or image. For each of B resamples we draw len(sequences) sequences WITH
replacement, pool every seed-level paired difference belonging to the resampled sequences
(a sequence contributes all 5 of its seed observations each time it's drawn), and take the
mean. This respects within-sequence correlation across seeds while still using all the
seed-level signal, consistent with PREREG's "resampled by sequence, not by image" rule
(images were never the resampling unit here regardless -- this generalizes the same
principle to the seed-level granularity these results are actually recorded at).

Comparisons reported:
1. Label-smoothing effect: AUROC(lambda) - AUROC(lambda=0.0), paired per (held_out, seed),
   for each dataset x each nonzero lambda. This is the grid's original research question.
2. Ensembling effect: AUROC(5-seed ensemble) - mean_seed(AUROC(native)), paired per
   (held_out, lambda), for each dataset.
3. Calibration effect: ECE(native) - ECE(temperature-scaled), paired per (held_out, seed,
   lambda), for each dataset. AUROC is excluded here since temperature scaling is a
   monotonic transform and cannot change it (verified exactly equal in
   run_uncertainty_analysis.py's output).
4. Architecture effect: AUROC(yolov8m) - AUROC(yolov8s), paired per (held_out, seed), at
   lambda=0.0 (the un-smoothed baseline), for each dataset.
5. MC-Dropout effect: AUROC(MC-Dropout mean-of-10-passes confidence) - AUROC(native
   single-pass confidence), paired per (held_out, seed), for each dataset -- read from
   study/results/mcdropout_analysis.json (written by run_mcdropout_analysis.py).
6. Cross-dataset shift: AUROC(in-domain) - AUROC(cross-dataset), paired per (held_out,
   seed), for each dataset x arch -- read from cross_dataset_analysis.json.
7. Perturbation effect: AUROC(original) - AUROC(perturbed) at worst-case severity 3,
   pooled across architectures, per dataset x perturbation type -- read from
   perturbation_analysis.json.
8. TTA effect: AUROC(TTA mean conf) - AUROC(native single-pass), paired per (held_out,
   seed), for each dataset x arch -- read from tta_analysis.json.
9. TTA-variance-as-score vs. chance (one-sample test against AUROC=0.5), pooled across
   both datasets and both architectures.
10. MC-Dropout-variance-as-score vs. chance (one-sample test against AUROC=0.5), pooled
    across both datasets (YOLOv8s only).

Comparisons 1-3, 6, and 8 are computed separately per architecture; 4 and 7 are computed
across/pooling both architectures (see each block's own comment for why); `by_key`/
`by_ens_key` are keyed on arch explicitly so a yolov8s and yolov8m run sharing the same
(dataset, held_out, seed, lambda) never collide/overwrite each other.
"""
import os
import sys
import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
N_BOOTSTRAP = 10000
RNG_SEED = 20261118  # fixed, reproducible


def cluster_bootstrap_ci(sequence_to_diffs, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """sequence_to_diffs: {sequence_id: [diff1, diff2, ...]} (one list per held-out sequence,
    containing that sequence's seed-level paired differences). Returns (mean_diff, lo95, hi95)."""
    rng = np.random.RandomState(seed)
    sequences = list(sequence_to_diffs.keys())
    n_seq = len(sequences)
    all_diffs = np.concatenate([np.asarray(v) for v in sequence_to_diffs.values()])
    observed_mean = float(np.mean(all_diffs))
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.choice(n_seq, size=n_seq, replace=True)
        pooled = np.concatenate([np.asarray(sequence_to_diffs[sequences[i]]) for i in drawn])
        boot_means[b] = np.mean(pooled)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return observed_mean, float(lo), float(hi)


def paired_test(sequence_to_diffs, label):
    all_diffs = np.concatenate([np.asarray(v) for v in sequence_to_diffs.values()])
    n_sequences = len(sequence_to_diffs)
    n_obs = len(all_diffs)
    mean_diff, lo, hi = cluster_bootstrap_ci(sequence_to_diffs)
    try:
        if np.allclose(all_diffs, 0):
            w_stat, p_value = None, 1.0
        else:
            w_stat, p_value = wilcoxon(all_diffs)
            w_stat, p_value = float(w_stat), float(p_value)
    except ValueError:
        w_stat, p_value = None, None
    return {
        "comparison": label, "n_sequences": n_sequences, "n_paired_obs": n_obs,
        "mean_diff": mean_diff, "bootstrap_ci95_lo": lo, "bootstrap_ci95_hi": hi,
        "wilcoxon_stat": w_stat, "wilcoxon_p": p_value,
    }


def main():
    analysis = json.load(open(os.path.join(RESULTS_DIR, "uncertainty_analysis.json")))
    per_run = analysis["per_run"]
    ensemble = analysis["ensemble"]

    # index per_run by key for fast lookup -- arch included so yolov8s/yolov8m never collide
    by_key = {(r["dataset"], r["held_out_sequence"], r["seed"], r["label_smoothing_lambda"], r["arch"]): r
              for r in per_run}
    by_ens_key = {(r["dataset"], r["held_out_sequence"], r["label_smoothing_lambda"], r["arch"]): r
                  for r in ensemble}

    datasets = sorted({r["dataset"] for r in per_run})
    archs = sorted({r["arch"] for r in per_run})
    report = []

    # --- 1. Label-smoothing effect on AUROC (per arch) ---
    for dataset in datasets:
        for arch in archs:
            held_outs = sorted({r["held_out_sequence"] for r in per_run
                                  if r["dataset"] == dataset and r["arch"] == arch})
            seeds = sorted({r["seed"] for r in per_run
                              if r["dataset"] == dataset and r["arch"] == arch})
            lambdas = sorted({r["label_smoothing_lambda"] for r in per_run
                                if r["dataset"] == dataset and r["arch"] == arch})
            nonzero_lambdas = [l for l in lambdas if l != 0.0]
            for lam in nonzero_lambdas:
                seq_diffs = defaultdict(list)
                for ho in held_outs:
                    for seed in seeds:
                        base = by_key.get((dataset, ho, seed, 0.0, arch))
                        treat = by_key.get((dataset, ho, seed, lam, arch))
                        if base is None or treat is None:
                            continue
                        if base["native_auroc"] is None or treat["native_auroc"] is None:
                            continue
                        seq_diffs[ho].append(treat["native_auroc"] - base["native_auroc"])
                if seq_diffs:
                    report.append(paired_test(seq_diffs,
                        f"{dataset} {arch}: AUROC(lam={lam}) - AUROC(lam=0.0)"))

    # --- 2. Ensembling effect on AUROC (per arch) ---
    for dataset in datasets:
        for arch in archs:
            held_outs = sorted({r["held_out_sequence"] for r in per_run
                                  if r["dataset"] == dataset and r["arch"] == arch})
            lambdas = sorted({r["label_smoothing_lambda"] for r in per_run
                                if r["dataset"] == dataset and r["arch"] == arch})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for lam in lambdas:
                    ens = by_ens_key.get((dataset, ho, lam, arch))
                    if ens is None or ens["ensemble_auroc"] is None:
                        continue
                    native_aurocs = [r["native_auroc"] for r in per_run
                                      if r["dataset"] == dataset and r["held_out_sequence"] == ho
                                      and r["label_smoothing_lambda"] == lam and r["arch"] == arch
                                      and r["native_auroc"] is not None]
                    if not native_aurocs:
                        continue
                    seq_diffs[ho].append(ens["ensemble_auroc"] - float(np.mean(native_aurocs)))
            if seq_diffs:
                report.append(paired_test(seq_diffs,
                    f"{dataset} {arch}: AUROC(5-seed ensemble) - AUROC(mean native seed)"))

    # --- 3. Temperature scaling effect on ECE (per arch) ---
    for dataset in datasets:
        for arch in archs:
            held_outs = sorted({r["held_out_sequence"] for r in per_run
                                  if r["dataset"] == dataset and r["arch"] == arch})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for r in per_run:
                    if r["dataset"] != dataset or r["held_out_sequence"] != ho or r["arch"] != arch:
                        continue
                    if r["native_ece"] is None or r["temp_ece"] is None:
                        continue
                    seq_diffs[ho].append(r["native_ece"] - r["temp_ece"])  # positive = temp scaling helps
            if seq_diffs:
                report.append(paired_test(seq_diffs,
                    f"{dataset} {arch}: ECE(native) - ECE(temperature-scaled)  [positive = calibration improved]"))

    # --- 4. Architecture effect on AUROC: yolov8m vs yolov8s, at lam=0.0 ---
    if "yolov8s" in archs and "yolov8m" in archs:
        for dataset in datasets:
            held_outs = sorted({r["held_out_sequence"] for r in per_run if r["dataset"] == dataset})
            seeds = sorted({r["seed"] for r in per_run if r["dataset"] == dataset})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for seed in seeds:
                    s = by_key.get((dataset, ho, seed, 0.0, "yolov8s"))
                    m = by_key.get((dataset, ho, seed, 0.0, "yolov8m"))
                    if s is None or m is None:
                        continue
                    if s["native_auroc"] is None or m["native_auroc"] is None:
                        continue
                    seq_diffs[ho].append(m["native_auroc"] - s["native_auroc"])
            if seq_diffs:
                report.append(paired_test(seq_diffs,
                    f"{dataset}: AUROC(yolov8m, lam=0.0) - AUROC(yolov8s, lam=0.0)"))

    # --- 5. MC-Dropout effect on AUROC vs. native single-pass confidence ---
    mcd_path = os.path.join(RESULTS_DIR, "mcdropout_analysis.json")
    if os.path.exists(mcd_path):
        mcd_rows = json.load(open(mcd_path))["per_run"]
        mcd_datasets = sorted({r["dataset"] for r in mcd_rows})
        for dataset in mcd_datasets:
            held_outs = sorted({r["held_out_sequence"] for r in mcd_rows if r["dataset"] == dataset})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for r in mcd_rows:
                    if r["dataset"] != dataset or r["held_out_sequence"] != ho:
                        continue
                    if r["native_lam0_auroc"] is None or r["mcd_mean_conf_auroc"] is None:
                        continue
                    seq_diffs[ho].append(r["mcd_mean_conf_auroc"] - r["native_lam0_auroc"])
            if seq_diffs:
                report.append(paired_test(seq_diffs,
                    f"{dataset}: AUROC(MC-Dropout mean conf) - AUROC(native single-pass)"))

    # --- 6. Cross-dataset shift effect: is the AUROC drop significantly > 0? ---
    cross_path = os.path.join(RESULTS_DIR, "cross_dataset_analysis.json")
    if os.path.exists(cross_path):
        cross_rows = json.load(open(cross_path))["per_run"]
        for dataset in sorted({r["dataset"] for r in cross_rows}):
            for arch in sorted({r["arch"] for r in cross_rows if r["dataset"] == dataset}):
                held_outs = sorted({r["held_out_sequence"] for r in cross_rows
                                      if r["dataset"] == dataset and r["arch"] == arch})
                seq_diffs = defaultdict(list)
                for ho in held_outs:
                    for r in cross_rows:
                        if (r["dataset"] != dataset or r["arch"] != arch
                                or r["held_out_sequence"] != ho or r["auroc_drop"] is None):
                            continue
                        seq_diffs[ho].append(r["auroc_drop"])
                if seq_diffs:
                    report.append(paired_test(seq_diffs,
                        f"{dataset} {arch}: AUROC(in-domain) - AUROC(cross-dataset)  [positive = shift hurts]"))

    # --- 7. Worst-case (severity=3) perturbation effect on AUROC, per type ---
    # Scoped to the most severe level only (not all 3 severities x 6 types = 18 more tests
    # per dataset) and POOLED ACROSS ARCHITECTURES (not split like comparisons 1-3/6/8) --
    # this is the worst-case robustness question a reader cares most about, and keeps the
    # Holm-Bonferroni family from growing so large that real effects get buried. The full
    # severity x architecture breakdown remains in perturbation_analysis.json /
    # perturbation_analysis_summary.csv for anyone who wants it; this just isn't every one
    # of those cells re-tested here as a separate hypothesis.
    pert_path = os.path.join(RESULTS_DIR, "perturbation_analysis.json")
    if os.path.exists(pert_path):
        pert_rows = json.load(open(pert_path))["per_run"]
        pert_types = sorted({r["perturbation"] for r in pert_rows})
        for dataset in sorted({r["dataset"] for r in pert_rows}):
            held_outs = sorted({r["held_out_sequence"] for r in pert_rows if r["dataset"] == dataset})
            for pert_name in pert_types:
                seq_diffs = defaultdict(list)
                for ho in held_outs:
                    for r in pert_rows:
                        if (r["dataset"] != dataset or r["held_out_sequence"] != ho
                                or r["perturbation"] != pert_name or r["severity"] != 3
                                or r["auroc_drop"] is None):
                            continue
                        seq_diffs[ho].append(r["auroc_drop"])
                if seq_diffs:
                    report.append(paired_test(seq_diffs,
                        f"{dataset} {pert_name} sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]"))

    # --- 8. TTA effect on AUROC vs. native single-pass confidence ---
    tta_path = os.path.join(RESULTS_DIR, "tta_analysis.json")
    if os.path.exists(tta_path):
        tta_rows = json.load(open(tta_path))["per_run"]
        for dataset in sorted({r["dataset"] for r in tta_rows}):
            for arch in sorted({r["arch"] for r in tta_rows if r["dataset"] == dataset}):
                held_outs = sorted({r["held_out_sequence"] for r in tta_rows
                                      if r["dataset"] == dataset and r["arch"] == arch})
                seq_diffs = defaultdict(list)
                for ho in held_outs:
                    for r in tta_rows:
                        if (r["dataset"] != dataset or r["arch"] != arch
                                or r["held_out_sequence"] != ho or r["tta_mean_conf_minus_native"] is None):
                            continue
                        seq_diffs[ho].append(r["tta_mean_conf_minus_native"])
                if seq_diffs:
                    report.append(paired_test(seq_diffs,
                        f"{dataset} {arch}: AUROC(TTA mean conf) - AUROC(native single-pass)"))

    # --- 9. TTA-variance-as-score vs. chance (AUROC=0.5): one-sample test, same cluster
    # bootstrap machinery, resampled by (dataset, held_out_sequence) pooled across both
    # architectures (the claim being tested is about the TTA-variance signal in general, not
    # per-architecture). "diffs" here is (AUROC - 0.5) rather than a paired difference between
    # two methods, but the resampling-by-sequence logic is identical.
    if os.path.exists(tta_path):
        seq_diffs = defaultdict(list)
        for r in tta_rows:
            if r["tta_neg_variance_auroc"] is None:
                continue
            seq_key = f"{r['dataset']}:{r['held_out_sequence']}"
            seq_diffs[seq_key].append(r["tta_neg_variance_auroc"] - 0.5)
        if seq_diffs:
            report.append(paired_test(seq_diffs,
                "pooled (both datasets, both archs): AUROC(TTA -variance as score) - 0.5  [one-sample test vs. chance]"))

    # --- 10. MC-Dropout-variance-as-score vs. chance (AUROC=0.5): same one-sample test,
    # for parity with comparison 9 above (MC-Dropout is YOLOv8s only, so this is pooled
    # across both datasets' held-out sequences, not architectures).
    if os.path.exists(mcd_path):
        seq_diffs = defaultdict(list)
        for r in mcd_rows:
            if r["mcd_neg_variance_auroc"] is None:
                continue
            seq_key = f"{r['dataset']}:{r['held_out_sequence']}"
            seq_diffs[seq_key].append(r["mcd_neg_variance_auroc"] - 0.5)
        if seq_diffs:
            report.append(paired_test(seq_diffs,
                "pooled (both datasets, YOLOv8s only): AUROC(MC-Dropout -variance as score) - 0.5  [one-sample test vs. chance]"))

    out_path = os.path.join(RESULTS_DIR, "statistics_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {out_path}\n")
    for row in report:
        sig = "***" if row["wilcoxon_p"] is not None and row["wilcoxon_p"] < 0.05 else ""
        print(f"{row['comparison']}")
        print(f"  n_sequences={row['n_sequences']} n_paired_obs={row['n_paired_obs']} "
              f"mean_diff={row['mean_diff']:.4f} 95% CI=[{row['bootstrap_ci95_lo']:.4f}, "
              f"{row['bootstrap_ci95_hi']:.4f}] wilcoxon_p={row['wilcoxon_p']} {sig}")
        print()


if __name__ == "__main__":
    main()
