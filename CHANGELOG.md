# Changelog

This changelog covers the corrected study in `study/`. Dates reflect when each milestone
was actually reached (see `study/PREREG.md` for the full narrative, including the reasoning
behind each correction as it happened).

## Why this study exists

The original submission (root-level `manuscript.tex`, `archive/`, `repo_staging/`) was
retracted after an internal audit (`audit/CHECKLIST.md`) found its headline results were not
supportable: an AUC=1.000 produced by grid-searching confidence thresholds on the evaluation
data itself, a label-smoothing effect that was never actually applied (the installed
Ultralytics version silently drops that training argument), and 4 of 5 claimed seed
checkpoints missing from disk entirely. This study re-does the work from scratch under a
pre-registered protocol, reusing none of the original code, data splits, or results.

## 2026-11-13 — Pre-registration

- Primary metric locked: threshold-free AUROC of confidence for detecting incorrect
  detections (IoU<0.5), computed on raw confidence/IoU with no threshold search on the
  evaluation side.
- Splitting rule locked: strictly grouped by sequence, nested leave-one-sequence-out CV,
  every split's image counts and sequence IDs printed to `study/results/splits.json` as
  proof of no leakage.
- Two datasets decided: OpenCAS (160 frames, 4 sequences) and EndoVis 2017 (initially
  planned as 10 sequences, ~1200 frames).

## 2026-11-15 — EndoVis correction, before any EndoVis training run

- Found the actual downloaded EndoVis mirrors only contain sequences 1–8, not 1–10 as
  originally planned (sequences 9–10, the official test set, aren't present in either Kaggle
  mirror used). Corrected to 8 sequences throughout.
- Found the GPU-hour estimate for the EndoVis grid was computed by scaling OpenCAS's cost by
  run count alone, ignoring that EndoVis has ~5.4x more training images per fold. Recomputed
  from measured per-image training time; EndoVis moved from 150 epochs to 28 epochs to match
  total SGD steps across the two datasets' very different per-fold image counts.

## 2026-11-15 — OpenCAS grid complete (80/80 runs)

- Verified bit-for-bit checkpoint divergence across every seed/λ pair before trusting any
  result.
- Found and fixed a real bug during this phase: the label-smoothing patch floored every
  background anchor's target to λ instead of 0, exploding the classification loss and
  collapsing training into a λ-insensitive degenerate state for any λ>0. Fixed (one-sided,
  foreground-only smoothing) and re-verified before training any of the 80 runs that count.

## 2026-11-18 — EndoVis grid complete (160/160 runs); uncertainty-method analysis complete for YOLOv8s

- Native confidence, temperature scaling, deep ensemble, and split-conformal calibration
  analyzed across the full 240-run YOLOv8s grid (both datasets).
- Headline finding at this point: label smoothing has **no significant effect** on the
  primary AUROC metric at any tested λ, on either dataset — directly contradicting the
  retracted manuscript's central claim.

## 2026-11-21 to 2026-12-01 — MC-Dropout and YOLOv8m grids

- MC-Dropout grid (60 runs: dropout inserted before the detection head, trained with it, not
  injected only at inference) and the full YOLOv8m grid (240 runs, matching the YOLOv8s
  protocol exactly) completed and verified.
- Temperature-scaling/conformal inner-val recovery for all 240 YOLOv8m checkpoints completed
  via a Kaggle GPU kernel (switched from local CPU inference partway through, after the CPU
  run proved too slow for 240 checkpoints — same deterministic inner-val split either way).
- New findings this phase: the label-smoothing null result reproduces independently on
  YOLOv8m; deep ensembling significantly helps on EndoVis (both architectures) but not
  OpenCAS; the larger YOLOv8m backbone does not improve, and significantly *hurts*,
  AUROC on OpenCAS; MC-Dropout shows no significant benefit over native confidence and its
  variance signal is indistinguishable from chance as an error detector; temperature scaling
  substantially and robustly improves calibration for YOLOv8m on OpenCAS specifically (the
  one case in the whole study where this survives sequence-level clustering).

## 2026-12-02 to 2026-12-03 — Gap-fill: cross-dataset shift, perturbations, TTA, statistics

- Cross-dataset shift (train on one dataset, evaluate on every image of the other),
  perturbation robustness (6 types x 3 severities), and TTA-variance evaluated against all
  480 native checkpoints via a Kaggle GPU kernel — inference only, no retraining.
- mAP50/50-95, the full selective-risk-at-coverage sweep, and the ensemble-size curve
  (M=1..5) added, computed from already-stored per-image predictions (no new inference).
- Holm-Bonferroni correction applied across all 44 statistical comparisons in the study,
  with the sequence-level cluster bootstrap as the primary test (not raw Wilcoxon) — 13/44
  comparisons survive full correction. The architecture effect noted above, while its
  bootstrap CI excludes 0, does **not** survive Holm-Bonferroni correction once tested
  alongside everything else; see `study/RESULTS.md` section 0 for the complete list.
- A sequence-aware (Mondrian) conformal calibration variant was tried against the
  undercoverage PREREG had already flagged — a real, partial improvement (coverage moved
  from ~82% toward the 90% target), not a full fix.
- 12 confidently-wrong failure cases rendered with ground-truth/predicted box overlays,
  selected to span both datasets, both architectures, and three failure categories (most
  confident wrong, near-miss, complete miss).
- Largest effect size in the entire study: cross-dataset shift, with a ~0.14 mean AUROC drop
  pooled across all four dataset x architecture combinations, significant and surviving
  correction in every case.

## 2026-12-05 to 2026-12-09 — Full-frame baseline, per-instrument sensitivity, 46-comparison recertification

- Found that both datasets' ground truth merges every visible instrument into a single box,
  and quantified how lenient this makes the primary metric: a constant full-frame prediction,
  with no model at all, already scores IoU≥0.5 on 62.6% of EndoVis frames and 23.75% of
  OpenCAS frames (`run_full_frame_baseline.py`).
- Built per-instrument ground-truth boxes (`build_per_instrument_boxes.py`) and re-scored all
  30,120 native predictions against the best-matching individual instrument instead of the
  merged box (`run_sensitivity_local_cpu.py`), confirming the full-frame-baseline concern is
  not purely hypothetical: under this any-instrument definition, EndoVis/YOLOv8s
  error-detection AUROC falls to near chance (mean 0.548) despite 0.692 under the merged box.
- Recomputed the *entire* pre-specified 46-comparison family under the any-instrument
  definition, not just the three checks examined first — gap-filling the 24 comparisons
  (temperature-scaling, MC-Dropout, TTA, severity-3 perturbations) that needed fresh
  any-instrument re-scoring via a Kaggle GPU kernel (`gapfill_sensitivity_kaggle.py`;
  ~372k image-inferences in 4.51h), then applying the identical
  cluster-bootstrap/Holm-Bonferroni protocol across the full family
  (`run_full_recertification.py`, `build_concordance_table.py`).
- Result: of the 14 findings that survive correction under the merged box, 10 hold under
  any-instrument re-scoring and 4 do not — both deep-ensembling comparisons, the
  EndoVis/YOLOv8s cross-dataset-shift cell, and the EndoVis Occlusion perturbation effect.
  Deep ensembling's apparent EndoVis benefit is therefore **not** counted among this study's
  robust findings, since it does not hold under both error-definition choices — see
  `study/RESULTS.md` section 11 and the manuscript's concordance table (Table 4; full 46-row
  table in Supplementary Materials Section S4).

## Commitment (unchanged throughout)

If any result under this protocol contradicts a claim in the retracted manuscript, the claim
is changed, not the result. No number in this study is hand-typed — every one is written by
code to a results JSON/CSV in `study/results/`, and every table/figure is generated from
those files.
