"""Generates every LaTeX table used in study/manuscript/main.tex, straight from
study/results/*.json/*.csv -- same rule as generate_results_report.py: no number in these
tables is hand-typed. Re-run after any analysis script re-runs and before recompiling the
manuscript.

Output: study/manuscript/tables/table_*.tex (standalone tabular environments, \\input into
the manuscript body).
"""
import os
import sys
import json
import csv

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
TABLES_DIR = os.path.join(REPO_ROOT, "manuscript", "tables")
os.makedirs(TABLES_DIR, exist_ok=True)


def tex_escape(s):
    return s.replace("_", "\\_").replace("%", "\\%")


def write(name, content):
    with open(os.path.join(TABLES_DIR, name), "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Wrote {name}")


def fmt(x, prec=3):
    if x is None:
        return "--"
    return f"{x:.{prec}f}"


def sig_mark(p, holm_survives=None):
    if holm_survives:
        return "\\textsuperscript{**}"
    if p is not None and p < 0.05:
        return "\\textsuperscript{*}"
    return ""


def main():
    report = json.load(open(os.path.join(RESULTS_DIR, "statistics_report.json")))
    corrected = json.load(open(os.path.join(RESULTS_DIR, "corrected_statistics_report.json")))["results"]
    survives_by_comparison = {r["comparison"]: r["SURVIVES_CORRECTION"] for r in corrected}

    # --- Table 1: primary metric (AUROC) by dataset x arch x lambda ---
    unc = json.load(open(os.path.join(RESULTS_DIR, "uncertainty_analysis.json")))
    per_run = unc["per_run"]
    from collections import defaultdict
    groups = defaultdict(list)
    for r in per_run:
        if r["native_auroc"] is not None:
            groups[(r["dataset"], r["arch"], r["label_smoothing_lambda"])].append(r["native_auroc"])

    rows = []
    for (dataset, arch, lam) in sorted(groups):
        vals = groups[(dataset, arch, lam)]
        rows.append((dataset, arch, lam, len(vals), float(np.mean(vals)), float(np.std(vals))))

    t1 = "\\begin{table}[H]\n\\caption{Primary metric (error-detection AUROC), mean $\\pm$ std pooled across held-out sequences and 5 seeds.}\n\\label{tab:primary}\n\\newcolumntype{C}{>{\\centering\\arraybackslash}X}\n\\begin{tabularx}{\\textwidth}{CCCCC}\n\\toprule\n\\textbf{Dataset} & \\textbf{Arch.} & $\\boldsymbol{\\lambda}$ & \\textbf{n} & \\textbf{AUROC (mean $\\pm$ std)}\\\\\n\\midrule\n"
    for (dataset, arch, lam, n, m, s) in rows:
        t1 += f"{tex_escape(dataset)} & {tex_escape(arch)} & {lam:g} & {n} & {fmt(m)} $\\pm$ {fmt(s)}\\\\\n"
    t1 += "\\bottomrule\n\\end{tabularx}\n\\end{table}\n"
    write("table_primary_metric.tex", t1)

    # --- Table 2: corrected significant findings (survives Holm-Bonferroni) ---
    survives = [r for r in corrected if r["SURVIVES_CORRECTION"]]
    t2 = ("\\begin{table}[H]\n\\caption{Comparisons surviving full correction: bootstrap 95\\% CI "
          "(resampled by held-out sequence) excludes 0 AND Holm-Bonferroni-adjusted Wilcoxon "
          "$p<0.05$, across all " + str(len(corrected)) + " comparisons tested in this study.}\n"
          "\\label{tab:corrected}\n"
          "\\newcolumntype{L}{>{\\raggedright\\arraybackslash\\footnotesize}X}\n"
          "\\begin{tabularx}{\\textwidth}{Lccc}\n\\toprule\n"
          "\\textbf{Comparison} & \\textbf{Mean $\\boldsymbol{\\Delta}$} & \\textbf{95\\% CI} & "
          "\\textbf{Holm-adjusted $p$}\\\\\n\\midrule\n")
    for r in survives:
        t2 += (f"{tex_escape(r['comparison'])} & {fmt(r['mean_diff'])} & "
               f"[{fmt(r['bootstrap_ci95_lo'])}, {fmt(r['bootstrap_ci95_hi'])}] & "
               f"{r['wilcoxon_p_holm_adjusted']:.2g}\\\\\n")
    t2 += "\\bottomrule\n\\end{tabularx}\n\\end{table}\n"
    write("table_corrected_findings.tex", t2)

    # --- Table 3: cross-dataset shift ---
    t3 = ("\\begin{table}[H]\n\\caption{Cross-dataset shift: AUROC(in-domain) $-$ AUROC(cross-dataset), "
          "paired per held-out sequence and seed. Positive = shift hurts.}\n\\label{tab:crossdataset}\n"
          "\\newcolumntype{C}{>{\\centering\\arraybackslash}X}\n"
          "\\begin{tabularx}{\\textwidth}{CCCCCC}\n\\toprule\n"
          "\\textbf{Trained on} & \\textbf{Arch.} & \\textbf{n seq} & \\textbf{Mean $\\boldsymbol{\\Delta}$ AUROC} & "
          "\\textbf{95\\% CI} & \\textbf{Wilcoxon $p$}\\\\\n\\midrule\n")
    for r in report:
        if "AUROC(in-domain) - AUROC(cross-dataset)" in r["comparison"]:
            dataset, arch = r["comparison"].split(":")[0].split(" ")
            surv = survives_by_comparison.get(r["comparison"], False)
            t3 += (f"{tex_escape(dataset)} & {tex_escape(arch)} & {r['n_sequences']} & "
                   f"{fmt(r['mean_diff'])}{sig_mark(r['wilcoxon_p'], surv)} & "
                   f"[{fmt(r['bootstrap_ci95_lo'])}, {fmt(r['bootstrap_ci95_hi'])}] & "
                   f"{r['wilcoxon_p']:.2g}\\\\\n")
    t3 += "\\bottomrule\n\\end{tabularx}\n\\\\[2pt]\\footnotesize\\textsuperscript{**}survives Holm-Bonferroni correction across all study comparisons.\n\\end{table}\n"
    write("table_cross_dataset.tex", t3)

    # --- Table 4: perturbation robustness (severity 3, both archs pooled) ---
    t4 = ("\\begin{table}[H]\n\\caption{Worst-case (severity 3 of 3) perturbation robustness: "
          "AUROC(original) $-$ AUROC(perturbed), both architectures pooled. Positive = perturbation hurts.}\n"
          "\\label{tab:perturbation}\n"
          "\\newcolumntype{C}{>{\\centering\\arraybackslash}X}\n"
          "\\begin{tabularx}{\\textwidth}{CCCCC}\n\\toprule\n"
          "\\textbf{Dataset} & \\textbf{Perturbation} & \\textbf{Mean $\\boldsymbol{\\Delta}$ AUROC} & "
          "\\textbf{95\\% CI} & \\textbf{Wilcoxon $p$}\\\\\n\\midrule\n")
    for r in report:
        if "sev3 (both archs pooled)" in r["comparison"]:
            head = r["comparison"].split(":")[0]
            dataset, pert_name = head.replace(" sev3 (both archs pooled)", "").split(" ", 1)
            surv = survives_by_comparison.get(r["comparison"], False)
            t4 += (f"{tex_escape(dataset)} & {tex_escape(pert_name)} & "
                   f"{fmt(r['mean_diff'])}{sig_mark(r['wilcoxon_p'], surv)} & "
                   f"[{fmt(r['bootstrap_ci95_lo'])}, {fmt(r['bootstrap_ci95_hi'])}] & "
                   f"{r['wilcoxon_p']:.2g}\\\\\n")
    t4 += "\\bottomrule\n\\end{tabularx}\n\\\\[2pt]\\footnotesize\\textsuperscript{**}survives Holm-Bonferroni correction across all study comparisons.\n\\end{table}\n"
    write("table_perturbation.tex", t4)

    # --- Table 5: grid completion summary ---
    def count_result_files(pattern):
        import glob
        return len(glob.glob(os.path.join(RESULTS_DIR, "*", pattern)))
    native_s = count_result_files("result_opencas_*lam*yolov8s.json") + count_result_files("result_endovis_*lam*yolov8s.json")
    native_m = count_result_files("result_opencas_*lam*yolov8m.json") + count_result_files("result_endovis_*lam*yolov8m.json")
    mcd = count_result_files("result_mcdropout_*.json")
    t5 = ("\\begin{table}[H]\n\\caption{Experimental grid completed for this study.}\n\\label{tab:grid}\n"
          "\\newcolumntype{C}{>{\\centering\\arraybackslash}X}\n"
          "\\begin{tabularx}{\\textwidth}{Xc}\n\\toprule\n\\textbf{Arm} & \\textbf{Runs}\\\\\n\\midrule\n"
          f"Native grid, YOLOv8s (2 datasets $\\times$ held-out sequences $\\times$ 5 seeds $\\times$ 4 $\\lambda$) & {native_s}\\\\\n"
          f"Native grid, YOLOv8m (identical protocol) & {native_m}\\\\\n"
          f"MC-Dropout (1 method variant $\\times$ held-out sequences $\\times$ 5 seeds) & {mcd}\\\\\n"
          f"Cross-dataset shift, perturbations, TTA-variance (evaluation only) & {native_s + native_m}\\\\\n"
          "\\bottomrule\n\\end{tabularx}\n\\end{table}\n")
    write("table_grid.tex", t5)

    # --- Table 6: data provenance (source, licence, redistribution status) ---
    # Not derived from a results JSON/CSV (there is no numeric "licence" field to compute) --
    # this is a factual statement about where the data came from, consistent with
    # PREREG.md's own licence-caveat section, reproduced here as a table for the manuscript.
    t6 = ("\\begin{table}[H]\n\\caption{Dataset provenance, licence, and redistribution status.}\n"
          "\\label{tab:provenance}\n"
          "\\newcolumntype{L}{>{\\raggedright\\arraybackslash\\footnotesize}X}\n"
          "\\begin{tabularx}{\\textwidth}{LLLL}\n\\toprule\n"
          "\\textbf{Dataset} & \\textbf{Source} & \\textbf{Licence} & \\textbf{Redistribution status}\\\\\n"
          "\\midrule\n"
          "OpenCAS & Rebuilt for this study from locally available raw frames and instrument "
          "masks & Not separately licensed by the original source; redistributed here as part "
          "of the study repository & Included in the study repository as rebuilt YOLO-format "
          "data\\\\\n"
          "EndoVis 2017 & Two public Kaggle mirrors of the Robotic Instrument Segmentation "
          "Challenge~\\cite{allan2019} (raw frames; instrument masks) & \\textbf{Unknown} on "
          "both Kaggle mirrors used; the authoritative official release gates data behind "
          "registration with its own terms & \\textbf{Not redistributed} -- not included in "
          "the study repository; obtain from the official Challenge release or the "
          "cited Kaggle mirrors directly, subject to their own terms\\\\\n"
          "\\bottomrule\n\\end{tabularx}\n"
          "\\\\[2pt]\\footnotesize See Section~\\ref{sec:limitations} and NEEDS-HUMAN.md for "
          "the recommendation to re-source EndoVis from the official release before any "
          "further redistribution.\n"
          "\\end{table}\n")
    write("table_provenance.tex", t6)

    # --- Table 7: EndoVis test-set-size-matched subsample ensemble experiment ---
    subsample_csv = os.path.join(RESULTS_DIR, "endovis_subsample_ensemble_summary.csv")
    if os.path.exists(subsample_csv):
        rows = list(csv.DictReader(open(subsample_csv)))
        t7 = ("\\begin{table}[H]\n\\caption{Ensemble-size curve (mean AUROC at M=1 vs. M=5) for "
              "EndoVis at its full held-out test-set size (69--75 images) vs. subsampled to "
              "exactly 40 images (matching OpenCAS's fixed per-fold test-set size, 200 random "
              "subsample draws), alongside OpenCAS's own native curve.}\n"
              "\\label{tab:subsample}\n"
              "\\newcolumntype{C}{>{\\centering\\arraybackslash}X}\n"
              "\\begin{tabularx}{\\textwidth}{CCCCC}\n\\toprule\n"
              "\\textbf{Arch.} & \\textbf{M} & \\textbf{EndoVis (full, 69--75 img)} & "
              "\\textbf{EndoVis (subsampled to 40 img)} & \\textbf{OpenCAS (native, 40 img)}\\\\\n"
              "\\midrule\n")
        for row in rows:
            t7 += (f"{tex_escape(row['arch'])} & {row['M']} & {fmt(float(row['endovis_full_mean'])) if row['endovis_full_mean'] else '--'} & "
                   f"{fmt(float(row['endovis_subsampled_to_40_mean'])) if row['endovis_subsampled_to_40_mean'] else '--'} & "
                   f"{fmt(float(row['opencas_native_mean'])) if row['opencas_native_mean'] else '--'}\\\\\n")
        t7 += "\\bottomrule\n\\end{tabularx}\n\\end{table}\n"
        write("table_subsample.tex", t7)
    else:
        write("table_subsample.tex",
              "\\begin{table}[H]\n\\caption{[NEEDS-HUMAN: endovis\\_subsample\\_ensemble\\_summary.csv "
              "not yet generated -- re-run run\\_endovis\\_subsample\\_ensemble.py and this script.]}\n"
              "\\label{tab:subsample}\n\\end{table}\n")

    print(f"\nAll tables written to {TABLES_DIR}")


if __name__ == "__main__":
    main()
