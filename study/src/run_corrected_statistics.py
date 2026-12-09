"""Phase 5b item B: multiple-comparison correction across every test in
study/results/statistics_report.json, with the cluster-bootstrap-by-sequence CI treated as
the PRIMARY test (per PREREG's "resampled by sequence, not by image" rule) and Wilcoxon's
raw p-value corrected via Holm-Bonferroni as a secondary check.

Why cluster bootstrap is primary, not Wilcoxon: Wilcoxon signed-rank treats every seed-level
observation as independent, but 5 seeds trained on the same held-out sequence are
correlated (same test images). The cluster bootstrap resamples whole sequences, which
respects that correlation. A finding is only called "significant" here if BOTH (a) its
bootstrap 95% CI excludes 0, AND (b) its Holm-corrected Wilcoxon p < 0.05 -- requiring
agreement between the two independently-flawed-in-different-directions tests, rather than
either one alone.

ΔECE sign convention (restated here since it's easy to misread): mean_diff =
ECE(native) - ECE(temperature-scaled). Positive means temperature scaling LOWERED the
ECE, i.e. improved calibration. Negative means temperature scaling made calibration worse.

Holm-Bonferroni: p-values sorted ascending; the k-th smallest (1-indexed) is compared
against alpha/(n-k+1) rather than Wilcoxon's raw alpha/n (Bonferroni) -- uniformly more
powerful than plain Bonferroni while controlling the same family-wise error rate.

Output: study/results/corrected_statistics_report.json and
study/results/corrected_statistics_table.csv (the final, corrected Table 2).
"""
import os
import json
import csv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
ALPHA = 0.05


def holm_bonferroni(p_values):
    """Returns a list of (original_index, adjusted_p, reject_null) in the ORIGINAL input
    order. Holm's step-down procedure: sort ascending, compare the k-th (1-indexed) against
    alpha/(n-k+1); once one fails to reject, all larger p-values also fail to reject (the
    step-down property) -- adjusted p-values are the running max of p_i*(n-i+1) to preserve
    monotonicity."""
    n = len(p_values)
    indexed = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [None] * n
    running_max = 0.0
    for rank, orig_idx in enumerate(indexed):  # rank is 0-indexed, so k = rank+1
        k = rank + 1
        raw_adj = p_values[orig_idx] * (n - k + 1)
        running_max = max(running_max, raw_adj)
        adjusted[orig_idx] = min(running_max, 1.0)
    reject = [adjusted[i] < ALPHA for i in range(n)]
    return adjusted, reject


def main():
    report = json.load(open(os.path.join(RESULTS_DIR, "statistics_report.json")))
    n = len(report)

    p_values = [r["wilcoxon_p"] if r["wilcoxon_p"] is not None else 1.0 for r in report]
    adjusted, reject = holm_bonferroni(p_values)

    corrected = []
    for i, r in enumerate(report):
        bootstrap_excludes_zero = (r["bootstrap_ci95_lo"] > 0) or (r["bootstrap_ci95_hi"] < 0)
        wilcoxon_holm_significant = bool(reject[i])
        both_agree_significant = bootstrap_excludes_zero and wilcoxon_holm_significant
        corrected.append({
            **r,
            "wilcoxon_p_holm_adjusted": adjusted[i],
            "bootstrap_ci_excludes_zero": bootstrap_excludes_zero,
            "wilcoxon_holm_significant": wilcoxon_holm_significant,
            "SURVIVES_CORRECTION": both_agree_significant,
        })

    out_path = os.path.join(RESULTS_DIR, "corrected_statistics_report.json")
    with open(out_path, "w") as f:
        json.dump({"n_comparisons": n, "alpha": ALPHA, "correction": "Holm-Bonferroni",
                     "primary_test": "cluster_bootstrap_by_sequence",
                     "results": corrected}, f, indent=2)
    print(f"Wrote {out_path}")

    csv_path = os.path.join(RESULTS_DIR, "corrected_statistics_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "n_sequences", "n_paired_obs", "mean_diff",
                     "bootstrap_ci95_lo", "bootstrap_ci95_hi", "bootstrap_ci_excludes_zero",
                     "wilcoxon_p_raw", "wilcoxon_p_holm_adjusted", "wilcoxon_holm_significant",
                     "SURVIVES_CORRECTION"])
        for r in corrected:
            w.writerow([r["comparison"], r["n_sequences"], r["n_paired_obs"],
                         round(r["mean_diff"], 4), round(r["bootstrap_ci95_lo"], 4),
                         round(r["bootstrap_ci95_hi"], 4), r["bootstrap_ci_excludes_zero"],
                         r["wilcoxon_p"], round(r["wilcoxon_p_holm_adjusted"], 6),
                         r["wilcoxon_holm_significant"], r["SURVIVES_CORRECTION"]])
    print(f"Wrote {csv_path}")

    n_survive = sum(1 for r in corrected if r["SURVIVES_CORRECTION"])
    print(f"\n{n} comparisons tested, Holm-Bonferroni alpha={ALPHA}")
    print(f"{n_survive} survive BOTH correction criteria (bootstrap CI excludes 0 AND Holm-adjusted Wilcoxon p<{ALPHA}):\n")
    for r in corrected:
        if r["SURVIVES_CORRECTION"]:
            print(f"  SURVIVES: {r['comparison']}  mean_diff={r['mean_diff']:.4f}  "
                  f"CI=[{r['bootstrap_ci95_lo']:.4f}, {r['bootstrap_ci95_hi']:.4f}]  "
                  f"holm_p={r['wilcoxon_p_holm_adjusted']:.4g}")
    print()
    for r in corrected:
        if not r["SURVIVES_CORRECTION"] and r["bootstrap_ci_excludes_zero"]:
            print(f"  BOOTSTRAP-ONLY (not Holm-significant): {r['comparison']}  "
                  f"holm_p={r['wilcoxon_p_holm_adjusted']:.4g}")
        elif not r["SURVIVES_CORRECTION"] and r["wilcoxon_holm_significant"]:
            print(f"  WILCOXON-ONLY (bootstrap CI crosses 0 -- NOT trustworthy per PREREG's "
                  f"sequence-resampling rule): {r['comparison']}")


if __name__ == "__main__":
    main()
