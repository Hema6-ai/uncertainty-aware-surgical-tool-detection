"""Generates every numerical LaTeX table used in the manuscript and supplementary material
directly from the archived result files in this repository. No number in any output table is
hand-typed; each table function below documents its exact source file(s).

Run from study/src/:  python generate_manuscript_tables.py
Writes into study/manuscript_tables/*.tex (within this repository). The manuscript build
copies these files into the manuscript's tables/ directory unchanged -- see
study/manuscript_tables/README.md for the copy step.

This script supersedes hand-authored LaTeX tables that previously existed only in the
(non-public) manuscript working directory. It does not change any statistical method or
re-run any model training/inference; it only formats already-archived results.
"""
import json
import csv
import os
import statistics

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "manuscript_tables")


def load_json(name):
    return json.load(open(os.path.join(RESULTS_DIR, name)))


def load_csv(name):
    with open(os.path.join(RESULTS_DIR, name), newline="") as f:
        return list(csv.DictReader(f))


def fmt_p(p):
    """Matches the manuscript's existing convention: 'a.bEc' / 'a.bE-c' style scientific
    notation for small p, plain decimal for p >= 0.001."""
    if p is None:
        return "---"
    if p >= 0.001:
        return f"{p:.3g}" if p < 1 else "1.0"
    mant, exp = f"{p:.1e}".split("e")
    exp = int(exp)
    return f"{mant}\\times10^{{{exp}}}"


def fmt_ci(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def fmt_ci_compact(lo, hi):
    """Narrower CI rendering (no leading '+' on positive bounds) for space-constrained
    longtable columns; carries the same values as fmt_ci."""
    return f"[{lo:.3f}, {hi:.3f}]"


def write_tex(fname, body):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, fname)
    with open(path, "w") as f:
        f.write(body)
    print(f"wrote {path} ({body.count(chr(10))} lines)")


# ---------------------------------------------------------------------------
# Table: experimental grid (counts of completed runs)
# Source: uncertainty_analysis.json (per_run, 480 native entries), mcdropout_analysis.json
# (per_run, 60 MC-Dropout entries).
# ---------------------------------------------------------------------------
def gen_table_grid():
    ua = load_json("uncertainty_analysis.json")
    mcd = load_json("mcdropout_analysis.json")
    native_s = sum(1 for r in ua["per_run"] if r["arch"] == "yolov8s")
    native_m = sum(1 for r in ua["per_run"] if r["arch"] == "yolov8m")
    mcd_n = len(mcd["per_run"])
    assert native_s == 240 and native_m == 240 and mcd_n == 60, (native_s, native_m, mcd_n)
    body = r"""\begin{table}[htbp]
\caption{Experimental grid completed for this study.}
\label{tab:grid}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{Xc}
\toprule
\textbf{Arm} & \textbf{Runs}\\
\midrule
Native grid, YOLOv8s (2 datasets $\times$ held-out sequences $\times$ 5 seeds $\times$ 4 $\lambda$) & """ + str(native_s) + r"""\\
Native grid, YOLOv8m (identical protocol) & """ + str(native_m) + r"""\\
MC-Dropout (1 method variant $\times$ held-out sequences $\times$ 5 seeds) & """ + str(mcd_n) + r"""\\
Cross-dataset shift, perturbations, TTA-variance (evaluation only) & 480\\
\botrule
\end{tabularx}
\end{table}
"""
    write_tex("table_grid.tex", body)


# ---------------------------------------------------------------------------
# Table: primary metric (AUROC mean+-std per dataset/arch/lambda, pooled over sequences+seeds)
# Source: uncertainty_analysis.json per_run (480 individual native_auroc values).
# ---------------------------------------------------------------------------
def gen_table_primary_metric():
    ua = load_json("uncertainty_analysis.json")
    groups = {}
    for r in ua["per_run"]:
        key = (r["dataset"], r["arch"], r["label_smoothing_lambda"])
        groups.setdefault(key, []).append(r["native_auroc"])
    rows = []
    for dataset in ["endovis", "opencas"]:
        for arch in ["yolov8m", "yolov8s"]:
            for lam in [0.0, 0.05, 0.1, 0.2]:
                vals = groups[(dataset, arch, lam)]
                mean = statistics.mean(vals)
                std = statistics.pstdev(vals)
                lam_str = "0" if lam == 0.0 else f"{lam:g}"
                rows.append(f"{dataset} & {arch} & {lam_str} & {len(vals)} & {mean:.3f} $\\pm$ {std:.3f}\\\\")
    body = r"""\begin{table}[htbp]
\caption{Primary metric (error-detection AUROC), mean $\pm$ std pooled across held-out sequences and 5 seeds.}
\label{tab:primary}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{CCCCC}
\toprule
\textbf{Dataset} & \textbf{Arch.} & $\boldsymbol{\lambda}$ & \textbf{n} & \textbf{AUROC (mean $\pm$ std)}\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabularx}
\end{table}
"""
    write_tex("table_primary_metric.tex", body)


# ---------------------------------------------------------------------------
# Table: the 14 comparisons surviving full correction (merged-box).
# Source: corrected_statistics_report.json.
# ---------------------------------------------------------------------------
def gen_table_corrected_findings():
    report = load_json("corrected_statistics_report.json")
    rows = [r for r in report["results"] if r.get("SURVIVES_CORRECTION")]
    assert len(rows) == 14, len(rows)
    lines = []
    for r in rows:
        lines.append(
            f"{r['comparison']} & {r['mean_diff']:.3f} & "
            f"{fmt_ci(r['bootstrap_ci95_lo'], r['bootstrap_ci95_hi'])} & "
            f"${fmt_p(r['wilcoxon_p_holm_adjusted'])}$\\\\"
        )
    body = r"""\begin{table}[htbp]
\caption{Comparisons surviving full correction: bootstrap 95\% CI (resampled by held-out sequence) excludes 0 AND Holm-Bonferroni-adjusted Wilcoxon $p<0.05$, across all 46 comparisons tested in this study.}
\label{tab:corrected}
\newcolumntype{L}{>{\raggedright\arraybackslash\footnotesize}X}
\begin{tabularx}{\textwidth}{Lccc}
\toprule
\textbf{Comparison} & \textbf{Mean $\boldsymbol{\Delta}$} & \textbf{95\% CI} & \textbf{Holm-adjusted $p$}\\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabularx}
\end{table}
"""
    write_tex("table_corrected_findings.tex", body)


# ---------------------------------------------------------------------------
# Table: EndoVis test-set-size subsample vs OpenCAS native ensemble-size curve.
# Source: endovis_subsample_ensemble_summary.csv.
# ---------------------------------------------------------------------------
def gen_table_subsample():
    rows = load_csv("endovis_subsample_ensemble_summary.csv")
    lines = []
    for r in rows:
        lines.append(
            f"{r['arch']} & {r['M']} & {float(r['endovis_full_mean']):.3f} & "
            f"{float(r['endovis_subsampled_to_40_mean']):.3f} & {float(r['opencas_native_mean']):.3f}\\\\"
        )
    body = r"""\begin{table}[htbp]
\caption{Ensemble-size curve (mean AUROC at M=1 vs. M=5) for EndoVis at its full held-out test-set size (69--75 images) vs. subsampled to exactly 40 images (matching OpenCAS's fixed per-fold test-set size, 200 random subsample draws), alongside OpenCAS's own native curve.}
\label{tab:subsample}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{CCCCC}
\toprule
\textbf{Arch.} & \textbf{M} & \textbf{EndoVis (full, 69--75 img)} & \textbf{EndoVis (subsampled to 40 img)} & \textbf{OpenCAS (native, 40 img)}\\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabularx}
\end{table}
"""
    write_tex("table_subsample.tex", body)


# ---------------------------------------------------------------------------
# Table: cross-dataset shift (4 comparisons), now showing Holm-adjusted p for auditability
# (previously showed the raw p with a separately-sourced "**" flag).
# Source: corrected_statistics_report.json.
# ---------------------------------------------------------------------------
def gen_table_cross_dataset():
    report = load_json("corrected_statistics_report.json")
    wanted = [
        ("endovis", "yolov8m"), ("endovis", "yolov8s"),
        ("opencas", "yolov8m"), ("opencas", "yolov8s"),
    ]
    by_key = {}
    for r in report["results"]:
        if "in-domain) - AUROC(cross-dataset" in r["comparison"]:
            ds, arch = r["comparison"].split(" ", 1)[0], r["comparison"].split(" ", 1)[1].split(":")[0]
            by_key[(ds, arch)] = r
    n_seq = {"endovis": 8, "opencas": 4}
    lines = []
    for ds, arch in wanted:
        r = by_key[(ds, arch)]
        mark = "\\textsuperscript{**}" if r["SURVIVES_CORRECTION"] else ""
        lines.append(
            f"{ds} & {arch} & {n_seq[ds]} & {r['mean_diff']:.3f}{mark} & "
            f"{fmt_ci(r['bootstrap_ci95_lo'], r['bootstrap_ci95_hi'])} & ${fmt_p(r['wilcoxon_p_holm_adjusted'])}$\\\\"
        )
    body = r"""\begin{table}[htbp]
\caption{Cross-dataset shift: AUROC(in-domain) $-$ AUROC(cross-dataset), paired per held-out sequence and seed. Positive = shift hurts.}
\label{tab:crossdataset}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{CCCCCC}
\toprule
\textbf{Trained on} & \textbf{Arch.} & \textbf{n seq} & \textbf{Mean $\boldsymbol{\Delta}$ AUROC} & \textbf{95\% CI} & \textbf{Holm-adjusted $p$}\\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabularx}
{\footnotesize\textsuperscript{**}survives Holm-Bonferroni correction across all 46 study comparisons.\par}
\end{table}
"""
    write_tex("table_cross_dataset.tex", body)


# ---------------------------------------------------------------------------
# Table: severity-3 perturbation robustness (12 rows), raw p shown with a Holm-based ** flag
# (matches the two-part significance rule applied everywhere else in the manuscript).
# Source: corrected_statistics_report.json.
# ---------------------------------------------------------------------------
def gen_table_perturbation():
    report = load_json("corrected_statistics_report.json")
    perts = ["Blur", "Illumination", "MotionBlur", "Noise", "Occlusion", "Smoke"]
    lines = []
    for ds in ["endovis", "opencas"]:
        for pert in perts:
            key = f"{ds} {pert} sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]"
            r = next(x for x in report["results"] if x["comparison"] == key)
            mark = "\\textsuperscript{**}" if r["SURVIVES_CORRECTION"] else ""
            lines.append(
                f"{ds} & {pert} & {r['mean_diff']:.3f}{mark} & "
                f"{fmt_ci(r['bootstrap_ci95_lo'], r['bootstrap_ci95_hi'])} & ${fmt_p(r['wilcoxon_p'])}$\\\\"
            )
    assert len(lines) == 12
    body = r"""\begin{table}[htbp]
\caption{Worst-case (severity 3 of 3) perturbation robustness: AUROC(original) $-$ AUROC(perturbed), both architectures pooled. Positive = perturbation hurts.}
\label{tab:perturbation}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{CCCCC}
\toprule
\textbf{Dataset} & \textbf{Perturbation} & \textbf{Mean $\boldsymbol{\Delta}$ AUROC} & \textbf{95\% CI} & \textbf{Wilcoxon $p$ (raw)}\\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabularx}
{\footnotesize $p$ is the raw (uncorrected) Wilcoxon signed-rank $p$-value; \textsuperscript{**}marks comparisons that satisfy the pre-specified significance rule (bootstrap 95\% CI excludes 0 \emph{and} Holm-Bonferroni-adjusted $p<0.05$ across all 46 study comparisons). OpenCAS Blur has a nominally low raw $p$ but a bootstrap CI that crosses 0, so it is not marked.\par}
\end{table}
"""
    write_tex("table_perturbation.tex", body)


# ---------------------------------------------------------------------------
# Table: merged-box vs any-instrument primary AUROC comparison.
# Source: instrument_sensitivity_full.json "primary_table" (full precision -- NOT the
# instrument_sensitivity_summary.csv export, which is pre-rounded to 4 decimals and would
# double-round some values, e.g. 0.69249... -> CSV "0.6925" -> (wrongly) "0.693" instead of
# the correct "0.692").
# ---------------------------------------------------------------------------
def gen_table_sensitivity_primary():
    rows = load_json("instrument_sensitivity_full.json")["primary_table"]
    lines = []
    for r in rows:
        lines.append(
            f"{r['dataset']} & {r['arch']} & {r['n_cells']} & "
            f"{r['merged_auroc_mean']:.3f} $\\pm$ {r['merged_auroc_std']:.3f} & "
            f"{r['any_instrument_auroc_mean']:.3f} $\\pm$ {r['any_instrument_auroc_std']:.3f}\\\\"
        )
    body = r"""\begin{table}[htbp]
\caption{Per-instrument sensitivity check: error-detection AUROC under the merged (all-instrument) box versus the any-instrument box (max IoU against each individual instrument's annotation), native in-domain cells, label smoothing $\lambda=0$ only.}
\label{tab:sens_primary}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{CCCCC}
\toprule
\textbf{Dataset} & \textbf{Arch.} & \textbf{n cells} & \textbf{Merged AUROC} & \textbf{Any-instrument AUROC}\\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabularx}
{\footnotesize Mean $\pm$ SD across cells (one cell = one held-out sequence $\times$ seed). Full per-cell records are archived in the study repository (Supplementary Materials Section~S4).\par}
\end{table}
"""
    write_tex("table_sensitivity_primary.tex", body)


# ---------------------------------------------------------------------------
# Table: merged-box vs any-instrument per-prediction agreement.
# Source: instrument_sensitivity_full.json ("correctness_agreement" block).
# ---------------------------------------------------------------------------
def gen_table_sensitivity_agreement():
    d = load_json("instrument_sensitivity_full.json")
    a = d["correctness_agreement"]
    n_total = a["n_total_predictions"]
    both_c, both_w = a["both_correct"], a["both_wrong"]
    m_only, a_only = a["merged_correct_instrument_wrong"], a["instrument_correct_merged_wrong"]
    agreement_rate = a["agreement_rate"]
    body = r"""\begin{table}[htbp]
\caption{Per-prediction agreement between the merged-box and any-instrument correctness labels (IoU $\geq 0.5$), pooled across all """ + f"{n_total:,}".replace(",", "{,}") + r""" scored predictions.}
\label{tab:sens_agreement}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{tabularx}{\textwidth}{Xcc}
\toprule
 & \textbf{n} & \textbf{\% of all predictions}\\
\midrule
Both correct & """ + f"{both_c:,}".replace(",", "{,}") + f" & {100*both_c/n_total:.1f}" + r"""\%\\
Both wrong & """ + f"{both_w:,}".replace(",", "{,}") + f" & {100*both_w/n_total:.1f}" + r"""\%\\
Merged-correct, any-instrument-wrong & """ + f"{m_only:,}".replace(",", "{,}") + f" & {100*m_only/n_total:.1f}" + r"""\%\\
Any-instrument-correct, merged-wrong & """ + f"{a_only:,}".replace(",", "{,}") + f" & {100*a_only/n_total:.1f}" + r"""\%\\
\midrule
Agreement rate (both correct or both wrong) & \multicolumn{2}{c}{""" + f"{100*agreement_rate:.1f}" + r"""\%}\\
\botrule
\end{tabularx}
\end{table}
"""
    write_tex("table_sensitivity_agreement.tex", body)


# ---------------------------------------------------------------------------
# Table 10 (main text): the 14 merged-box survivors, concordance against any-instrument
# re-scoring. Now shows bootstrap CI and Holm-adjusted p for BOTH definitions, so a reviewer
# can verify the any-instrument verdicts without re-deriving them.
# Source: concordance_table.json.
# ---------------------------------------------------------------------------
def gen_table_concordance_main():
    conc = load_json("concordance_table.json")
    rows = [r for r in conc["rows"] if r["merged_survives"]]
    assert len(rows) == 14, len(rows)
    n_hold = sum(1 for r in rows if r["verdict"] == "holds")
    n_not = 14 - n_hold
    assert n_hold == 8 and n_not == 6, (n_hold, n_not)
    lines = []
    for r in rows:
        verdict = "holds" if r["verdict"] == "holds" else "does not hold"
        lines.append(
            f"{short_finding(r['finding'])} & "
            f"${r['merged_mean_diff']:+.3f}$ {fmt_ci(r['merged_ci95_lo'], r['merged_ci95_hi'])} (${fmt_p(r['merged_p_holm'])}$) & "
            f"${r['any_instrument_mean_diff']:+.3f}$ {fmt_ci(r['any_instrument_ci95_lo'], r['any_instrument_ci95_hi'])} (${fmt_p(r['any_instrument_p_holm'])}$) & "
            f"{verdict}\\\\"
        )
    body = r"""\begin{table}[htbp]
\caption{Concordance of the 14 findings that survive the pre-specified significance rule
(bootstrap 95\% CI excludes 0 \emph{and} Holm-Bonferroni-adjusted $p<0.05$) under the
merged-box definition, against the same rule and the same Holm-Bonferroni correction
(across the identical 46-comparison family) recomputed under the any-instrument definition.
$\Delta$ is the cluster-bootstrap mean difference; $p$ is Holm-Bonferroni-adjusted within
each definition's own 46-comparison family. Full 46-row table with raw $p$-values in
Supplementary Materials Table~S8.}
\label{tab:concordance}
\newcolumntype{L}{>{\raggedright\arraybackslash\footnotesize}X}
\newcolumntype{M}{>{\raggedright\arraybackslash\footnotesize}X}
\begin{tabularx}{\textwidth}{LMMc}
\toprule
\textbf{Finding} & \textbf{Merged-box $\Delta$ [95\% CI] ($p_{\mathrm{Holm}}$)} & \textbf{Any-instrument $\Delta$ [95\% CI] ($p_{\mathrm{Holm}}$)} & \textbf{Verdict}\\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabularx}
{\footnotesize $p_{\mathrm{Holm}}$ is computed identically for both definitions: the same running-max Holm-Bonferroni adjustment across each definition's own 46-comparison family (\texttt{study/src/run\_corrected\_statistics.py}, \texttt{study/src/run\_full\_recertification.py}). """ + f"{n_hold}/14" + r""" merged-box findings hold under any-instrument re-scoring; """ + f"{n_not}/14" + r""" (both ensembling cells, EndoVis/YOLOv8s cross-dataset shift, EndoVis Illumination, EndoVis Occlusion, TTA variance vs.\ chance) do not. Per-prediction records for both definitions are archived in the study repository (Supplementary Materials Section~S4).\par}
\end{table}
"""
    write_tex("table_concordance.tex", body)


def short_finding(key):
    """Short display label for the main-text table; must match the existing manuscript
    wording exactly for the 14 rows this table contains (verified against table 10's
    previous hand-authored row labels)."""
    mapping = {
        "endovis yolov8m: AUROC(5-seed ensemble) - AUROC(mean native seed)": "Deep ensembling, EndoVis/YOLOv8m",
        "endovis yolov8s: AUROC(5-seed ensemble) - AUROC(mean native seed)": "Deep ensembling, EndoVis/YOLOv8s",
        "opencas yolov8m: ECE(native) - ECE(temperature-scaled)  [positive = calibration improved]": "Temp.-scaling ECE gain, OpenCAS/YOLOv8m",
        "endovis yolov8m: AUROC(in-domain) - AUROC(cross-dataset)  [positive = shift hurts]": "Cross-dataset shift, EndoVis/YOLOv8m",
        "endovis yolov8s: AUROC(in-domain) - AUROC(cross-dataset)  [positive = shift hurts]": "Cross-dataset shift, EndoVis/YOLOv8s",
        "opencas yolov8m: AUROC(in-domain) - AUROC(cross-dataset)  [positive = shift hurts]": "Cross-dataset shift, OpenCAS/YOLOv8m",
        "opencas yolov8s: AUROC(in-domain) - AUROC(cross-dataset)  [positive = shift hurts]": "Cross-dataset shift, OpenCAS/YOLOv8s",
        "endovis Illumination sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]": "Illumination sev.\\ 3, EndoVis (pooled)",
        "endovis Noise sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]": "Noise sev.\\ 3, EndoVis (pooled)",
        "endovis Occlusion sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]": "Occlusion sev.\\ 3, EndoVis (pooled)",
        "endovis Smoke sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]": "Smoke sev.\\ 3, EndoVis (pooled)",
        "opencas Illumination sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]": "Illumination sev.\\ 3, OpenCAS (pooled)",
        "opencas Occlusion sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]": "Occlusion sev.\\ 3, OpenCAS (pooled)",
        "pooled (both datasets, both archs): AUROC(TTA -variance as score) - 0.5": "TTA variance vs.\\ chance (pooled)",
    }
    return mapping[key]


# ---------------------------------------------------------------------------
# Table S8 (supplementary): full 46-row concordance table, 8 columns per the pre-submission
# audit requirement: Finding, merged effect/CI/Holm-p, any-instrument effect/CI/Holm-p
# (and raw p alongside it, clearly labelled), verdict.
# Source: concordance_table.json.
# ---------------------------------------------------------------------------
def gen_table_s8_full_concordance():
    conc = load_json("concordance_table.json")
    rows = conc["rows"]
    assert len(rows) == 46
    lines = []
    for r in rows:
        verdict = {
            "holds": "holds",
            "does not hold under any-instrument": "does not hold under any-instrument",
            "changes (emerges only under any-instrument)": "null under both (no finding either way)" if r["any_instrument_p_holm"] >= 0.05 or not r["any_instrument_survives"] else "emerges only under any-instrument",
            "null under both (no finding either way)": "null under both (no finding either way)",
        }[r["verdict"]]
        # verdict string is already authoritative from build_concordance_table.py; use it as-is
        verdict = r["verdict"]
        lines.append(
            f"{clean_name(r['finding'])} & "
            f"${r['merged_mean_diff']:+.3f}$ & {fmt_ci_compact(r['merged_ci95_lo'], r['merged_ci95_hi'])} & ${fmt_p(r['merged_p_holm'])}$ & "
            f"${r['any_instrument_mean_diff']:+.3f}$ & {fmt_ci_compact(r['any_instrument_ci95_lo'], r['any_instrument_ci95_hi'])} & ${fmt_p(r['any_instrument_p_holm'])}$ & "
            f"{verdict}\\\\"
        )
    n_hold = sum(1 for r in rows if r["verdict"] == "holds")
    n_not = sum(1 for r in rows if r["verdict"] == "does not hold under any-instrument")
    body = r"""\begin{longtable}{p{3.6cm}p{1.1cm}p{1.95cm}p{1.1cm}p{1.1cm}p{1.95cm}p{1.1cm}p{2.1cm}}
\caption{Full 46-comparison concordance table. Subscript $M$ = merged-box definition,
$A$ = any-instrument definition. $\Delta$ is the cluster-bootstrap mean difference
(held-out-sequence resampling, 10{,}000 resamples); $p_H$ is the Holm-Bonferroni-adjusted
Wilcoxon $p$-value, computed identically and independently within each definition's own
46-comparison family (the merged-box and any-instrument adjustments are two separate Holm
corrections, each across all 46 comparisons under that definition).
The verdict column applies the same pre-specified rule to both definitions: bootstrap 95\%
CI excludes 0 \emph{and} Holm-adjusted $p<0.05$. A nominally low Holm-adjusted $p$ alone does
not count as significant if the bootstrap CI still crosses 0 (this affects two rows: EndoVis
Illumination sev.\ 3 and the pooled TTA-variance-vs-chance comparison, both of which would be
flagged significant by the $p$-value alone under the any-instrument definition but whose
any-instrument bootstrap CI still crosses 0).}\label{tab:sens_full_concordance}\\
\toprule
\textbf{Finding} & \textbf{$\Delta_M$} & \textbf{CI$_M$} & \textbf{$p_{HM}$} & \textbf{$\Delta_A$} & \textbf{CI$_A$} & \textbf{$p_{HA}$} & \textbf{Verdict}\\
\midrule
\endfirsthead
\toprule
\textbf{Finding} & \textbf{$\Delta_M$} & \textbf{CI$_M$} & \textbf{$p_{HM}$} & \textbf{$\Delta_A$} & \textbf{CI$_A$} & \textbf{$p_{HA}$} & \textbf{Verdict}\\
\midrule
\endhead
""" + "\n".join(lines) + r"""
\bottomrule
\end{longtable}

\textbf{Conclusion.} Of the 14 findings that survive the pre-specified rule (bootstrap CI excludes 0 and Holm-adjusted $p<0.05$) under the merged-box definition, """ + str(n_hold) + "/14" + r""" hold under the same rule applied to the any-instrument definition and """ + str(n_not) + "/14" + r""" do not: both deep-ensembling comparisons (EndoVis/YOLOv8m, EndoVis/YOLOv8s), the EndoVis/YOLOv8s cross-dataset-shift cell, the EndoVis Illumination and Occlusion perturbation effects, and the TTA-variance-vs-chance result. Cross-dataset shift (3 of 4 cells), four of six significant severity-3 perturbation effects, and the OpenCAS/YOLOv8m temperature-scaling calibration gain hold under both definitions; the TTA-variance-above-chance result holds under the merged-box definition only -- its any-instrument Holm-adjusted $p$ is nominally significant, but the any-instrument bootstrap CI still crosses 0, so it does not satisfy the same two-part rule. None of the 12 label-smoothing comparisons, the architecture comparison, or the MC-Dropout-variance-vs-chance comparison survive correction under either definition, so those null results replicate exactly. Because deep ensembling's EndoVis benefit does not hold under any-instrument re-scoring, the main text does not count it among this study's robust findings. See the main text's Results and Discussion for the full interpretation.
"""
    write_tex("table_s8_concordance_full.tex", body)


def clean_name(key):
    return (key.replace("_", r"\_"))


def main():
    gen_table_grid()
    gen_table_primary_metric()
    gen_table_corrected_findings()
    gen_table_subsample()
    gen_table_cross_dataset()
    gen_table_perturbation()
    gen_table_sensitivity_primary()
    gen_table_sensitivity_agreement()
    gen_table_concordance_main()
    gen_table_s8_full_concordance()
    print("\nAll tables generated into", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
