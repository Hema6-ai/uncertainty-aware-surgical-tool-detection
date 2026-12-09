"""Builds study/manuscript/supplementary.tex from already-computed results files -- no
hand-typed numbers. Copies the 12 failure-case PNGs into manuscript/figures/supplementary/ so
the standalone supplementary document compiles independently of the main manuscript's layout.

Figure/table numbers are never hand-typed as strings (that was the source of a numbering bug
in an earlier revision, where the table's "Fig." column said "S2" while the actual rendered
caption said "Figure 1"): \\thefigure/\\thetable are redefined to the S-prefixed MDPI
supplementary convention, and every cross-reference uses \\label/\\ref so the rendered number
and the referencing text can never drift apart.

Sections: S1 ensemble-size curve + test-set-size subsample (existing); S2 failure case index
(existing); S3 full-frame/mean-GT-box baseline (new, resubmission item 1a/1b); S4 per-instrument
sensitivity analysis (new, resubmission item 2 -- written with real numbers once
instrument_sensitivity_summary.json exists from the Kaggle re-inference pass, otherwise a
pending placeholder, same convention as this project's earlier subsample-experiment stub).
"""
import os
import csv
import json
import shutil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
MANUSCRIPT_DIR = os.path.join(REPO_ROOT, "manuscript")
FIG_DIR = os.path.join(MANUSCRIPT_DIR, "figures")
SUPP_FIG_DIR = os.path.join(FIG_DIR, "supplementary")
os.makedirs(SUPP_FIG_DIR, exist_ok=True)

FAILURE_DIR = os.path.join(RESULTS_DIR, "failure_analysis")
INDEX_PATH = os.path.join(FAILURE_DIR, "failure_analysis_index.json")

CATEGORY_LABEL = {
    "most_confident_wrong": "Most confident wrong prediction",
    "near_miss": "Near miss",
    "complete_miss": "Complete miss",
}


def tex_escape(s):
    return str(s).replace("_", "\\_")


def build_s1():
    curve_rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, "endovis_subsample_ensemble_summary.csv"))))
    t = ["\\begin{table}[H]",
         "\\caption{Ensemble-size curve (mean AUROC), EndoVis at full held-out test-set "
         "size vs.\\ subsampled to exactly 40 images (OpenCAS's fixed per-fold size, 200 "
         "random draws), alongside OpenCAS's own native curve.}",
         "\\label{tab:subsample}",
         "\\centering",
         "\\begin{tabular}{ccccc}",
         "\\toprule",
         "\\textbf{Arch.} & \\textbf{M} & \\textbf{EndoVis (full)} & "
         "\\textbf{EndoVis (subsampled to 40)} & \\textbf{OpenCAS (native)}\\\\",
         "\\midrule"]
    for row in curve_rows:
        t.append(f"{tex_escape(row['arch'])} & {row['M']} & "
                  f"{float(row['endovis_full_mean']):.3f} & "
                  f"{float(row['endovis_subsampled_to_40_mean']):.3f} & "
                  f"{float(row['opencas_native_mean']):.3f}\\\\")
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    fig = ["\\begin{figure}[H]",
           "\\centering",
           "\\includegraphics[width=0.75\\textwidth]{figures/ensemble_size_curve.pdf}",
           "\\caption{Ensemble-size curve (AUROC vs.\\ number of seeds averaged, "
           "$M=1$--$5$) for both architectures and both datasets. EndoVis gains "
           "monotonically with ensemble size; OpenCAS does not.}",
           "\\label{fig:ensemble_curve}",
           "\\end{figure}"]

    return "\n".join([
        "\\section*{S1. Ensemble-Size Curve and the Test-Set-Size Subsample Experiment}",
        "",
        "Full numeric results for the test-set-size hypothesis test described in the main "
        "text (Section~3.6, Robustness Evaluation; Section~4, Deep Ensembling subsection). "
        "All values are computed directly from the study's archived results files in the "
        "public repository; no value in this document is hand-typed.",
        "",
        "\n".join(fig),
        "",
        "\n".join(t),
    ])


def build_s2():
    failure_index = json.load(open(INDEX_PATH))
    t = ["\\begin{table}[H]",
         "\\caption{Index of the 12 failure cases shown in the figures below: "
         "confidently-wrong predictions (confidence $\\geq$ the cell's temperature-scaled "
         "threshold $\\tau$, IoU against the merged ground-truth box $<0.5$), three per "
         "dataset/architecture combination (one most-confident-wrong, one near-miss, one "
         "complete-miss).}",
         "\\label{tab:failure_index}",
         "\\centering",
         "\\footnotesize",
         "\\begin{tabular}{clllccc}",
         "\\toprule",
         "\\textbf{Fig.} & \\textbf{Dataset} & \\textbf{Arch.} & \\textbf{Category} & "
         "\\textbf{Confidence} & \\textbf{IoU} & $\\boldsymbol{\\tau}$\\\\",
         "\\midrule"]

    fig_blocks = []
    for i, case in enumerate(failure_index, 1):
        src_png = os.path.join(FAILURE_DIR, case["figure_file"])
        dst_png = os.path.join(SUPP_FIG_DIR, case["figure_file"])
        shutil.copyfile(src_png, dst_png)

        fig_label = f"fig:case{i}"
        t.append(f"\\ref{{{fig_label}}} & {tex_escape(case['dataset'])} & "
                  f"{tex_escape(case['arch'])} & {tex_escape(CATEGORY_LABEL[case['category']])} & "
                  f"{case['confidence']:.3f} & {case['iou']:.3f} & {case['tau']:.3f}\\\\")

        fig_blocks.append(
            "\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=0.55\\textwidth]{{figures/supplementary/{case['figure_file']}}}\n"
            f"\\caption{{{tex_escape(case['dataset']).upper()}, {tex_escape(case['arch'])}, "
            f"{CATEGORY_LABEL[case['category']]} (sequence {tex_escape(case['sequence'])}, "
            f"frame {tex_escape(case['filename'])}): confidence {case['confidence']:.3f}, "
            f"IoU {case['iou']:.3f} against the merged ground-truth box ($\\tau={case['tau']:.3f}$). "
            "Green: merged ground-truth box; red: predicted box.}\n"
            f"\\label{{{fig_label}}}\n\\end{{figure}}\n")
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    return "\n".join([
        "\\section*{S2. Failure Case Index}",
        "",
        "The 12 cases below are confidently-wrong predictions selected under the fixed rule "
        "described in the main text's Failure Analysis section: confidence at or above the "
        "cell's own temperature-scaled decision threshold $\\tau$, combined with IoU $<0.5$ "
        "against the merged (all-instrument) ground-truth box. Three cases are shown per "
        "dataset/architecture combination. As discussed in the main text, the ground-truth "
        "box in every case is the union of all visible instruments' extents, not a "
        "single-instrument box; apparent localization failure in several of these examples "
        "reflects this merged-box labelling convention rather than the model detecting the "
        "wrong class of object.",
        "",
        "\n".join(t),
        "",
        "\\clearpage",
        "\n".join(fig_blocks),
    ])


def build_s3():
    baseline = json.load(open(os.path.join(RESULTS_DIR, "full_frame_baseline.json")))
    inst_opencas = json.load(open(os.path.join(RESULTS_DIR, "per_instrument_boxes_opencas.json")))
    inst_endovis = json.load(open(os.path.join(RESULTS_DIR, "per_instrument_boxes_endovis.json")))
    pct_multi_endovis = 100 * sum(1 for v in inst_endovis.values() if len(v["boxes"]) > 1) / len(inst_endovis)
    pct_multi_opencas = 100 * sum(1 for v in inst_opencas.values() if len(v["boxes"]) > 1) / len(inst_opencas)
    t = ["\\begin{table}[H]",
         "\\caption{Full-frame and mean-ground-truth-box baselines against the merged "
         "ground-truth box (no model, no learning): a constant box covering the entire "
         "frame, and the dataset's own mean ground-truth box, scored by the same "
         "IoU~$\\geq$~0.5 criterion used for model predictions throughout this study.}",
         "\\label{tab:fullframe}",
         "\\centering",
         "\\footnotesize",
         "\\begin{tabular}{lcccc}",
         "\\toprule",
         "\\textbf{Dataset} & \\textbf{N} & \\textbf{Full-frame hit rate} & "
         "\\textbf{Mean-GT-box hit rate} & \\textbf{Mean-GT-box (norm.\\ w$\\times$h)}\\\\",
         "\\midrule"]
    for dataset in ["opencas", "endovis"]:
        b = baseline[dataset]
        wh = b["mean_gt_box_normalized_xcycwh"]
        t.append(f"{tex_escape(dataset)} & {b['n_images']} & "
                  f"{b['full_frame_box_vs_gt']['frac_iou_ge_0.5']:.3f} & "
                  f"{b['mean_gt_box_vs_gt']['frac_iou_ge_0.5']:.3f} & "
                  f"{wh[2]:.3f}$\\times${wh[3]:.3f}\\\\")
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    endovis_rate = baseline["endovis"]["full_frame_box_vs_gt"]["frac_iou_ge_0.5"]
    opencas_rate = baseline["opencas"]["full_frame_box_vs_gt"]["frac_iou_ge_0.5"]

    return "\n".join([
        "\\section*{S3. Full-Frame and Mean-Ground-Truth-Box Baselines}",
        "",
        "\\begin{sloppypar}",
        "A constant box covering the entire image frame, with no model and no learning, "
        "already achieves IoU~$\\geq$~0.5 against the merged ground-truth box on "
        f"{endovis_rate*100:.1f}\\% of EndoVis images and {opencas_rate*100:.1f}\\% of "
        "OpenCAS images (Table~\\ref{tab:fullframe}). This is a direct consequence of the "
        "merged (all-instrument) ground-truth box convention discussed throughout the main "
        f"text: on EndoVis, {pct_multi_endovis:.1f}\\% of frames contain more than one "
        f"distinct instrument (vs.\\ {pct_multi_opencas:.1f}\\% on OpenCAS; "
        "Section~S4), so the merged box frequently spans most of the frame, and a "
        "trivial full-frame box is already a lenient, near-majority-correct baseline under "
        "this study's own IoU~$\\geq$~0.5 criterion. This does not by itself show that the "
        "trained models' \\emph{predictions} are degenerate full-frame boxes -- that "
        "question is answered directly using real predicted box coordinates in "
        "Section~S4 -- but it does mean that a non-trivial fraction of any model's "
        "apparent detection accuracy on EndoVis is attributable to the leniency of the task "
        "definition itself, not necessarily to the model distinguishing individual "
        "instruments from background.",
        "\\end{sloppypar}",
        "",
        "\n".join(t),
    ])


def build_s4():
    path = os.path.join(RESULTS_DIR, "instrument_sensitivity_summary.json")
    if not os.path.exists(path):
        return "\n".join([
            "\\section*{S4. Per-Instrument Sensitivity Analysis}",
            "",
            "\\begin{sloppypar}\\footnotesize",
            "[PENDING: this section is generated by "
            "\\texttt{study/src/\\allowbreak run\\_instrument\\_sensitivity\\_analysis.py} "
            "once the Kaggle GPU re-inference pass "
            "(\\texttt{study/kaggle\\_upload/\\allowbreak "
            "run\\_instrument\\_sensitivity\\_kaggle.py}) "
            "completes and its output is downloaded to "
            "\\texttt{study/results/\\allowbreak sensitivity\\_results.json}. See "
            "NEEDS-HUMAN.md if this "
            "placeholder is still present in a document intended for submission.]",
            "\\end{sloppypar}",
        ])
    # Populated once the Kaggle job's results are downloaded and processed locally; see
    # run_instrument_sensitivity_analysis.py for the table/figure generation logic used here.
    summary = json.load(open(path))
    return summary.get("supplementary_tex", "")


def main():
    body = "\n\n".join([build_s1(), "\\clearpage", build_s2(), "\\clearpage", build_s3(),
                          "\\clearpage", build_s4()])

    tex = "\n".join([
        "\\documentclass[11pt]{article}",
        "\\usepackage[a4paper,margin=1in]{geometry}",
        "\\usepackage{graphicx}",
        "\\usepackage{booktabs}",
        "\\usepackage{float}",
        "\\usepackage{longtable}",
        "\\usepackage{amsmath}",
        "\\usepackage{amssymb}",
        "\\usepackage[hidelinks]{hyperref}",
        "\\renewcommand{\\thefigure}{S\\arabic{figure}}",
        "\\renewcommand{\\thetable}{S\\arabic{table}}",
        "\\title{Supplementary Materials: Uncertainty Quantification for YOLO-Based Surgical "
        "Tool Detection: A Sequence-Grouped Evaluation with a Pre-Specified Analysis Protocol "
        "and Mostly Negative Results}",
        "\\author{}",
        "\\date{}",
        "\\begin{document}",
        "\\maketitle",
        "",
        body,
        "",
        "\\end{document}",
        "",
    ])

    out_path = os.path.join(MANUSCRIPT_DIR, "supplementary.tex")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
