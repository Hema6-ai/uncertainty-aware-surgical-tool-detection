# NEEDS-HUMAN.md

Every item below is something the AI could not verify, complete, or decide without fabricating
information, per the hard rule "do not invent citations, DOIs, or results; if you cannot verify
something, put it in a final NEEDS-HUMAN list instead of guessing." Each corresponds to an
inline `[NEEDS-HUMAN: ...]` marker in `main.tex` (marker locations given below) plus several
process-level decisions documented here. This version supersedes the previous NEEDS-HUMAN.md
now that the full 46-comparison-family any-instrument re-certification (Section 3 below) has
completed: a Kaggle GPU kernel (`gapfill-sensitivity-analysis`) ran the remaining ~372k
image-inferences (perturbations, TTA, temperature-scaling inner-validation, MC-Dropout clean-pass
re-scoring) needed to cover all 46 pre-specified comparisons under the any-instrument definition,
and the concordance against the merged-box headline results is now written into `main.tex`'s
"Per-Instrument Sensitivity Check" subsection (new Table "Concordance of ..."), the Discussion,
Conclusions, Abstract, and Supplementary Materials Section S4 (full 46-row table).

## 1. Inline markers in `main.tex` (must be resolved before submission)

1. ~~**Corresponding author email**~~ — resolved. `\corres{...}` (near line 29) is now filled in
   as `phema7696@gmail.com`, and both authors' ORCID iDs are attached (`P. Hema`,
   0009-0000-6870-8548; `Sakthi Swarrup J`, 0000-0002-7085-295X), with P. Hema marked as
   corresponding author (`*`). Source: an earlier manuscript draft (`MRCAS.pdf`) that carried
   this author/contact metadata; please double-check it is still current before submission.
2. ~~**Author Contributions / CRediT statement**~~ — resolved. P.H.: conceptualization,
   methodology, software, validation, formal analysis, investigation, data curation,
   writing---original draft. S.S.J.: conceptualization, methodology, validation, formal analysis,
   writing---review and editing, supervision, project administration.
3. ~~**Funding statement**~~ — resolved. Confirmed by the authors as "This research received no
   external funding."
4. ~~**Data Availability Statement**~~ — resolved. Now points to
   `https://github.com/Hema6-ai/uncertainty-aware-surgical-tool-detection` (release v1.0); the
   GitHub tag/release `v1.0` was created against commit `77c35b7` and pushed so the citation
   resolves. No Zenodo DOI was requested or created.
5. ~~**Conflicts of Interest statement**~~ — resolved. Confirmed by the authors as "The authors
   declare no conflicts of interest."

Both bibliography entries flagged in the previous version of this file
(`sherkatghanad2024`, `murugesan2023`) have since been resolved by direct publisher-page
verification and no longer carry `[NEEDS-HUMAN: ...]` markers: `sherkatghanad2024` is
confirmed published in *Knowledge-Based Systems*, vol. 327, article 114123,
DOI 10.1016/j.knosys.2025.114123 (not *Medical Image Analysis*, as an earlier pass had
assumed from a misleading secondary listing); `murugesan2023`'s year is confirmed 2023
(*Medical Image Analysis*, vol. 87), not 2024 as an earlier pass had taken from an arXiv
preprint header.

## 2. Reference list: count and one unresolved DOI

- **Count**: 31 fully verified entries, below the requested 35–50 range. Every one of the 31
  was individually verified (title, full author list — no "et al." — venue, year, and a
  DOI/arXiv identifier) and recorded in `refs_check.csv`. Rather than pad the list with
  citations that could not be verified to the same standard (a direct violation of the "do not
  invent citations" rule), the shortfall is reported here. If more references are wanted,
  additional verified candidates should be sourced by an author with full-text database access
  (e.g., institutional access to IEEE Xplore / ScienceDirect / Google Scholar) rather than by
  further open-web search, which has already been exhausted for the topics covered.
- **`tran2023`** (Tran, Nguyen, Dinh, ICSSE 2023): venue, authors, and IEEE Xplore document
  number (10227217) were confirmed, but a resolvable DOI was not found in search results. Listed
  in `refs_check.csv` as "partial."

## 3. Per-instrument sensitivity analysis and full 46-comparison recertification: complete

Item 2 of the final pre-submission instructions required re-scoring every prediction against
the best-matching *individual* instrument box (not the merged all-instrument box) on the
already-trained checkpoints, without retraining, and recomputing the **entire pre-specified
46-comparison family** (not just the three checks examined in the previous pass) under that
alternative scoring rule, with the same cluster-bootstrap-by-held-out-sequence,
10,000-resample, Holm-Bonferroni protocol, then reporting a finding-by-finding concordance
table. **This is now done.**

- Per-instrument ground-truth boxes: `study/src/build_per_instrument_boxes.py` →
  `study/results/per_instrument_boxes_opencas.json`, `per_instrument_boxes_endovis.json`.
- 22 of the 46 comparisons (label smoothing, ensembling pooled across all λ, architecture,
  cross-dataset shift) required no new inference and were computed directly from the existing
  native/cross-dataset any-instrument IoU records.
- The remaining 24 (temperature-scaling ECE, MC-Dropout, TTA, severity-3 perturbations)
  required new any-instrument re-scoring. A local-CPU re-inference script
  (`study/src/run_gapfill_sensitivity_local_cpu.py`, ~27–28h estimated) was started as a
  fallback, then superseded by a Kaggle GPU kernel
  (`sweety611/gapfill-sensitivity-analysis`, code at
  `study/kaggle_upload/gapfill_kernel/run_gapfill_sensitivity_kaggle.py`) for speed. The first
  kernel push failed immediately on a Kaggle input-mount path change (datasets now nest under
  `/kaggle/input/datasets/<owner>/<slug>/` rather than `/kaggle/input/<slug>/` directly); the
  discovery helper was fixed to check both layouts and the kernel re-pushed successfully.
  **Completed: 1500/1500 jobs (480 temperature-scaling + 480 TTA + 480 perturbation + 60
  MC-Dropout), 0 errors, in 4.51h on Kaggle GPU** → downloaded to
  `study/results/gapfill_sensitivity_results.json`. Spot-checked against the original study's
  recorded confidences/IoUs before use (near-exact agreement, confirming the re-inference
  reproduces the published pipeline).
- `study/src/run_full_recertification.py` combines the native/cross-dataset any-instrument
  records with the gap-fill results to compute all 46 comparisons under the any-instrument
  definition and apply Holm-Bonferroni correction across the full family →
  `study/results/full_recertification_any_instrument.json`.
- `study/src/build_concordance_table.py` merges this against the merged-box headline results
  (`study/results/corrected_statistics_report.json`) to produce the finding-by-finding
  concordance →  `study/results/concordance_table.json` (46 rows; 14 of them — the
  merged-box-significant findings — also appear in `main.tex`'s new Table "Concordance of ...").
- `study/src/run_instrument_sensitivity_analysis.py` was extended to emit the full 46-row
  concordance table and a corrected "Conclusion" paragraph into Supplementary Materials
  Section S4 (`instrument_sensitivity_summary.json`'s `supplementary_tex` field), replacing the
  previous ad hoc, λ=0-only-subsample ensembling analysis.
- **Result: of the 14 findings that survive Holm-Bonferroni correction under the merged box, 10
  hold under any-instrument re-scoring and 4 do not** — both deep-ensembling comparisons
  (EndoVis/YOLOv8m, EndoVis/YOLOv8s), the EndoVis/YOLOv8s cross-dataset-shift cell, and the
  EndoVis Occlusion perturbation effect. This superseded an earlier, narrower analysis (based on
  a λ=0-only ensembling subsample) that had reported OpenCAS/YOLOv8s's small merged-box decline
  "reversing to a gain" under any-instrument scoring; the properly pooled-across-all-λ
  computation shows no such reversal (OpenCAS ensembling is non-significant, p≈1.0, under
  *either* box definition). `main.tex`'s Abstract, Results, Discussion, and Conclusions were all
  updated to remove deep ensembling from the study's "robust findings" accordingly, since it
  does not hold under both definitions.
  - **Failure Analysis case (Figure 10/task 413) resolved**: the real predicted box is small
    (5.7% of frame area) with excellent any-instrument IoU (0.930), confirming the "pure
    labelling-convention artifact" hypothesis rather than a degenerate model prediction.
  - **Item 1(c)/(d), predicted-box degeneracy**: 44.9%/43.8% of real EndoVis predictions
    (YOLOv8m/YOLOv8s) cover over 80% of the frame, vs. 1.75%/5.1% on OpenCAS — confirming the
    full-frame-baseline concern is not purely hypothetical on EndoVis — though predicted area
    alone does not mechanically predict merged-box correctness (AUROC 0.42/0.40 on EndoVis,
    i.e. slightly below chance).
- No human action needed on this item; it is reported here only as a record of what changed
  since the previous NEEDS-HUMAN.md (which described a partial, three-finding sensitivity
  check rather than the full 46-comparison recertification).

## 4. Full-frame baseline: complete, and now reported in the main text

Item 1(a)/(b) of the final pre-submission instructions (full-frame-box and mean-GT-box
baselines) required no model inference and is fully complete: computed directly from existing
ground-truth label geometry by `study/src/run_full_frame_baseline.py` →
`study/results/full_frame_baseline.json`, and now reported both in the main text
(Section "The Merged-Box Convention Allows a Trivial Full-Frame Box to Score as Correct",
and the strengthened merged-box bullet in Limitations) and in Supplementary Materials
Section S3. Headline numbers: a constant full-frame box alone scores IoU~$\geq$~0.5 on 62.6%
of EndoVis images and 23.75% of OpenCAS images.

Items 1(c)/(d) — the fraction of each model's actual predictions that are near-full-frame, and
the AUROC of predicted-box area as an error-detection score — are now also complete, as part of
the per-instrument sensitivity analysis (Section 3 above): 44.9%/43.8% of real EndoVis
predictions (YOLOv8m/YOLOv8s) cover over 80% of the frame, vs. 1.75%/5.1% on OpenCAS. The
Failure Analysis subsection of `main.tex` now states the resolved finding directly (predicted
box for the Figure 10 case is small and non-degenerate) rather than withholding judgment.

## 5. EndoVis dataset licence (data-provenance table, Table 6 / `tab:provenance`)

The EndoVis 2017 data used in this study came from two public Kaggle mirrors of the Robotic
Instrument Segmentation Challenge. Neither mirror's licence terms could be confirmed as
**known** — both are listed as "Unknown" in the provenance table. The authoritative official
challenge release gates data behind its own registration and terms, which were not reviewed in
this session.

**Recommendation**: before any further redistribution of this study's EndoVis-derived
artifacts (model checkpoints trained on it, cropped images, etc.), re-source the raw data from
the official challenge release directly and confirm its redistribution terms. The data itself
is correctly **not** included in the study repository (see Table 6); only derived numeric
results are.

## 6. Local compile environment vs. final submission compile

Per the explicit instruction for this pass, the canonical `main.tex` now has the `pdftex`
class option **restored**:
`\documentclass[jimaging,article,submit,pdftex,moreauthors]{Definitions/mdpi}` — matching the
exact required documentclass line. This environment has no genuine pdfTeX installation (only
`tectonic`, an XeTeX-based engine), so local verification compiles were run from a disposable
**sandboxed copy** of the manuscript directory (a temporary scratch directory, recreated fresh
each verification pass) with `pdftex` stripped and `Definitions/logo-mdpi.eps` swapped for a
pre-extracted PNG — both changes exist only in that throwaway sandbox, never in the canonical
repository files, which is why the restored `pdftex` option in the real `main.tex` is safe to
leave in place.

- `MDPI.pdf` and `supplementary.pdf` in `study/manuscript/` were rebuilt from this sandboxed
  verification process after the full 46-comparison recertification and concordance table
  (Section 3) were written into both documents (with the pdftex option temporarily removed and
  the PNG logo substituted, sandbox-side only) and confirmed to compile with **zero `??`
  references, zero undefined citations, and zero undefined cross-references**, abstract at
  exactly 200 words, and every table/figure referenced in text (all confirmed by
  `run_qa_checks.py` plus direct inspection of the rendered PDF text, not just the compile log).
  `main.pdf` is now 20 pages and `supplementary.pdf` 15 pages (both grew by one new table: the
  main-text concordance table and the supplementary full 46-row concordance table,
  respectively).
- **Before real submission, an author with access to a genuine `pdflatex` installation**
  (standard in Overleaf and most TeX Live installs) **must recompile `main.tex` as-is** (with
  `pdftex` in place and the original `.eps` logo, neither of which needs to change) to produce
  the final submission-ready PDF. The sandboxed-build PDFs in this repository are a
  best-effort stand-in for review, not the final artifact.
- Residual cosmetic LaTeX warnings observed in the sandboxed build (none affect rendered
  content): two `Invalid UTF-8 byte or sequence` warnings from `lineno.sty:296` (MDPI's own
  unmodified template file, not this study's content); a small number of underfull-hbox
  warnings from short last lines of justified paragraphs and table cells — all normal LaTeX
  line-fill artifacts, verified by direct inspection of the rendered PDF, not missing or
  garbled text.

## 7. Cover letter

`cover_letter.md` states the submission history truthfully (an earlier version was submitted
to another journal and desk-rejected without peer review; the authors' own subsequent audit,
prompted by that rejection, found the evaluation-threshold error) and reports the corrected
study's actual mostly-negative results, including the cross-dataset-shift direction finding
and a pointer to the new full-frame-baseline / per-instrument sensitivity work in
Supplementary Sections S3-S4. Corresponding author and contact details are now filled in
(P. Hema, `phema7696@gmail.com`). One `[NEEDS-HUMAN: ...]` marker remains at the top: the
actual submission date, which depends on when the manuscript is actually submitted and so
cannot be filled in in advance.
