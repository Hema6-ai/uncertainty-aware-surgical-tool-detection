# Pre-registration — Uncertainty-Aware Surgical Tool Detection (fresh study)

Written and committed before any training run in this `study/` folder. This supersedes
and voids all numeric claims from the prior notebook (`archive/Uncertainty-Aware Surgical
Tool Detection.ipynb`) and the current `manuscript.tex`. Nothing from the old notebook is
reused here — new dataset build, new training code, new evaluation code, from scratch.

## Execution order (DECIDED, 2026-11-13, real GPU timing from a probe kernel)

Measured on a Kaggle Tesla T4 (3-epoch probe, not a guess): YOLOv8s = 11.29 s/epoch,
YOLOv8m = 6.76 s/epoch. The full grid (both datasets x 5 seeds x 4 label-smoothing values)
costs ~130 GPU-hours -- 4-5 weeks of free-tier Kaggle quota. Author decision: run OpenCAS
first, at full pre-registered rigor (4 sequences x 5 seeds x 4 lambdas = 80 runs, YOLOv8s,
150 epochs, **43.3 GPU-hours** -- corrected from an earlier arithmetic slip that said
~21.6; 21.6 was actually the 2-lambda-only number, re-confirmed with the author before
launching), get those results in hand, then add EndoVis as a confirmed second pass. This
is a sequencing decision, not a scope cut -- EndoVis stays in PREREG's data section above
and nothing about either dataset's protocol changes. Split into 6 batches of <=15 runs
(<=8.5 GPU-hours each) to stay under a single Kaggle GPU session's time limit; batches run
as weekly quota allows.

**OpenCAS grid: COMPLETE (2026-11-15).** All 80/80 runs trained and verified (bit-for-bit
checkpoint divergence confirmed across every seed/lambda pair; AUROC values sane, no
collapse). This did surface a real bug first: the label-smoothing patch was flooring every
background anchor's target to lambda instead of 0, exploding cls_loss ~45x and collapsing
training into a lambda-insensitive degenerate state for any lambda>0 -- fixed (one-sided,
foreground-only smoothing) and re-verified before any of the 80 runs that count were
trained. Total actual cost ~43 GPU-hours (matches pre-reg estimate) plus a small amount of
invalidated/smoke-test compute while diagnosing the bug.

**EndoVis correction (2026-11-15, before any EndoVis training run).** Two estimation errors
caught before launching:

1. `build_dataset_endovis.py` never actually applied the subsampling this document
   describes below (75 frames/sequence) -- it built the full, unsampled dataset: 1778
   frames across 8 sequences (after dropping 22 empty-mask frames), ~13x more frames/fold
   than planned. Also, sequences 9-10 (the official 300-frame/sequence test set) are not
   present in the Kaggle mirror actually available (`ljhstaunch/endovis2017` /
   `aithammadiabdellatif/endovis-2017-labels`) -- only sequences 1-8 exist there. Fixed:
   `subsample_endovis.py` deterministically keeps every 3rd frame per sequence (no random
   seed to record -- the same frames are selected every time this is re-run), giving 593
   frames total, ~69-75/sequence, ~518-524 train images per LOSO fold. **This document's
   data section below is corrected to say 8 sequences, not 10** -- sequences 9-10 were
   never actually used.
2. The "~87 GPU-hours" implied for EndoVis (130 total - 43.3 OpenCAS) was never actually
   computed from the probe's measured rate scaled by EndoVis's per-fold image count -- it
   silently assumed EndoVis runs cost the same as OpenCAS runs (just 2x the run count).
   They don't: even after fix #1 above, ~520 train images/fold is ~5.4x OpenCAS's ~96, so
   150 epochs on EndoVis would cost ~320 GPU-hours, not ~87.

   **Fix: match total SGD steps rather than epoch count.** OpenCAS used ~6 steps/epoch
   (96 images / batch 16) x 150 epochs = ~900 total steps. EndoVis gets ~33 steps/epoch
   (520/16) x 28 epochs = ~924 total steps -- comparable total gradient updates despite
   the different epoch count, decided purely from known dataset sizes before any EndoVis
   training run (not fit to any result). **EndoVis: 160 runs (8 held-out sequences x 5
   seeds x 4 lambdas), YOLOv8s, 28 epochs.** A 3-config smoke test on real Kaggle GPU
   (seq_1 held out, seed 7, lambda in {0.0, 0.1, 0.2}) confirmed: cls_loss at a sane scale
   throughout (no repeat of the exploded-loss bug), loss still gently decreasing but
   clearly decelerated by epoch 28 (not in free-fall), 93% correct detections at IoU>=0.5
   on held-out test images (not degenerate), and genuine per-lambda checkpoint divergence
   (297/355 tensors differ, cls_loss monotonically higher with higher lambda at every
   epoch). It also measured the real training-loop time directly: 0.082-0.083 hours
   (~4.9-5.0 min) per run -- notably faster per-image than the synthetic timing-probe's
   11.29 s/epoch would scale to (~48.9 s/epoch), most likely because that probe's 3-epoch
   measurement amortizes a one-time dataloader/model setup cost over only 3 epochs,
   inflating its per-epoch estimate. Using this real measurement plus a small per-run
   overhead allowance (~1 min): **~160 runs x ~6 min/run = ~16 GPU-hours** for the full
   EndoVis grid -- revised down from the ~61 GPU-hour estimate the probe-scaled math above
   gave, which was itself already a major correction of the original ~87-hour assumption.
   Split into 4 batches of 40 runs (2 held-out sequences each), comfortably under a single
   Kaggle session's time limit even at a conservative per-run estimate.

## Why this is needed (see `audit/CHECKLIST.md` for full evidence trail)

- The published "AUC = 1.000" came from grid-searching ~160 confidence thresholds on the
  same 64 validation images used to report results, stopping once a hardcoded target
  ("beat 0.961") was hit. Re-measured honestly (raw confidence vs. raw IoU≥0.5, no
  threshold search): **AUC = 0.615**, Spearman ρ p = 0.54 (not significant).
- `label_smoothing=0.1`, described as "the critical enabler," was never actually applied —
  the installed Ultralytics version silently drops that `.train()` kwarg. Verified by
  inspecting the checkpoint's own saved training config (no such key present) and by
  reproducing the drop directly from `ultralytics/cfg/__init__.py`'s `removed_keys` set.
- The "ablation without label smoothing" in the old notebook was a hardcoded `print()`
  statement, not a real second training run.
- Only 1 of 5 claimed seed checkpoints survives on disk; the other 4 seeds' real metrics
  (recovered from the notebook's own retained output) were never transcribed into the
  manuscript's seed table.

## Primary metric (locked before any training)

**Threshold-free AUROC of confidence for detecting incorrect detections** (IoU < 0.5),
computed on raw per-image confidence and raw IoU — no forced relabeling of low-confidence
predictions as "failures," no threshold search on the metric-computation side.

## Secondary metrics (also locked)

- AUPR for the same error-detection task.
- AURC (area under the risk-coverage curve) and selective risk at fixed coverage levels
  (coverage = {0.9, 0.7, 0.5, 0.3}).
- Standard detection metrics: mAP50, mAP50-95, precision/recall at a τ chosen on train/val
  only.
- Detection-aware ECE and Brier score (binned on raw confidence, not threshold-gated).
- Confident-wrong rate: fraction of predictions with confidence ≥ τ and IoU < 0.5.
- Per-perturbation (7 types × 3 severities): AUROC drop, abstention rate, confident-wrong
  rate, relative to the Original condition.

## Data — DECIDED (2026-11-13, updated same day on author instruction)

**Two datasets, both used:**

1. **OpenCAS**, 160 frames, 4 sequences (OP1–OP4). Confirmed locally available with
   instrument masks, cleanest provenance, rebuilt fresh into YOLO format for this study
   with sequence IDs retained (`study/data/`).
2. **EndoVis 2017** (Robotic Instrument Segmentation Challenge, already cited as
   `allan2019`), sourced from Kaggle mirrors at the author's direction:
   - `aithammadiabdellatif/endovis-2017-labels` (masks: BinarySegmentation /
     PartsSegmentation / TypeSegmentation, 10 `instrument_dataset_N` sequences).
   - `ljhstaunch/endovis2017` (matching raw frames, `seq_N_frame*.bmp`).
   - **Corrected 2026-11-15** (see "EndoVis correction" above): only sequences 1–8 are
     actually present in these two mirrors — sequences 9–10 (the official 300-frame/seq
     test set) do not exist in the data actually downloaded, so the original "10
     sequences, ~1200 frames" plan is revised to **8 sequences, subsampled to ~69–75
     frames each (593 frames total)** via deterministic every-3rd-frame sampling from the
     full 225/sequence training set (after dropping 22 frames with an all-background
     mask). Still several times larger per-fold than OpenCAS (~520 vs ~96 train images),
     which is why EndoVis uses 28 epochs instead of OpenCAS's 150 (see above).

**Licence caveat — disclosed, not resolved.** Both Kaggle mirrors list licence as
"unknown." The authoritative source is the official EndoVis 2017 Grand Challenge site,
which gates the real dataset behind registration with its own terms; an unlicensed Kaggle
re-upload does not constitute a verified redistribution right. Used here on the author's
explicit instruction after this was flagged. This will be stated plainly in the eventual
paper's data-availability/ethics section — not silently assumed clean — and the authors
should independently confirm their right to use this specific redistribution, or re-source
the same data from the official registration-gated release, before submission.

**Cross-dataset shift test:** back in scope now that both datasets are available — train on
one, evaluate on the other (see Phase 2/3), in addition to synthetic perturbations.

## Splitting rule (locked)

- Strictly grouped by sequence/video — no frame from a given sequence appears in more than
  one split, under any condition.
- **Nested leave-one-sequence-out CV.** OpenCAS has only 4 sequences (OP1–OP4), so there is
  no 5 sequence available for a separate held-out fold on top of LOSO-CV itself. Resolved
  as nested CV: for each of the 4 outer folds, the held-out sequence is that fold's test set
  (touched exactly once, for final metrics). τ and the temperature-scaling parameter are
  tuned using only the 3 training sequences inside that fold (via an inner split/inner CV
  among those 3), never touching the held-out sequence. This gives 4 independent test
  evaluations (one per sequence), each with its own tuning done strictly inside the other 3
  sequences — equivalent in spirit to a held-out test fold, adapted to a 4-sequence dataset.
- Per-split image counts and sequence IDs are printed and saved to `study/results/splits.json`
  as proof of no leakage, for every split actually used (`src/build_dataset.py` does this).

## Threshold / temperature / seed selection rule (locked)

- τ (confidence threshold) and temperature-scaling parameter are fit using only the 3
  training sequences within each outer fold (inner split), never the held-out sequence.
  The held-out sequence is touched exactly once, for that fold's final metrics, after all
  tuning on the other 3 sequences is frozen.
- All 5 seeds are trained and reported as mean ± std. No best-seed selection, ever.
- No threshold grid search is performed against the evaluation data at metric-reporting
  time (this is precisely the mechanism that produced the old AUC=1.000 artifact).

## Training variants (Phase 2)

1. Baseline: no label smoothing (real control — patched loss with λ=0, verified via
   `study/src/label_smoothing.py` + `study/src/test_label_smoothing.py`).
2. Label smoothing λ ∈ {0.05, 0.1, 0.2}, applied via a direct patch to
   `v8DetectionLoss.get_assigned_targets_and_loss` (Ultralytics' own `label_smoothing`
   kwarg is non-functional in the installed version — confirmed, see audit). Verified
   applied by inspecting actual target tensors inside the loss during a real training step.
3. Architectures: YOLOv8s and YOLOv8m.

Because Ultralytics' `train_args`/`args.yaml` has no field for this custom patch, every run
writes its own `run_config.json` recording: architecture, seed, fold, label-smoothing λ,
and a hash of the training script, alongside Ultralytics' own output.

## Uncertainty methods compared (Phase 2)

Native confidence; temperature scaling (fit on val only); deep ensemble of 5 *actually
distinct* seeds; MC Dropout done properly (dropout inserted before the head, trained with
it, sampled at test time — not injected only at inference as the old notebook did); test-
time augmentation variance; split conformal / conformal risk control with sequence-grouped
calibration (empirical coverage reported on test).

## Statistics (Phase 2/3)

Paired comparisons between methods across seeds/folds (Wilcoxon signed-rank or paired
bootstrap), effect sizes, and confidence intervals resampled **by sequence**, not by image.

**Status (2026-12-01): data collection complete for every arm in this pre-registration.**
- Native grid, YOLOv8s: OpenCAS 80/80, EndoVis 160/160 (unchanged since 2026-11-18).
- Native grid, YOLOv8m: OpenCAS 80/80, EndoVis 160/160 (newly complete) -- same protocol,
  same epoch budgets, same checkpoints-verified-distinct procedure as the YOLOv8s pass.
- MC Dropout: 60/60 runs (OpenCAS 20, EndoVis 40 -- 1 seed x held-out-sequence cell each,
  not the full 4-lambda grid, since MC Dropout is a single method variant, not swept across
  label-smoothing values). Dropout inserted before the detection head, trained with it (not
  injected only at inference), sampled 10x at test time; every checkpoint's tensor-divergence
  from its native lambda=0.0 counterpart (same held-out/seed) was confirmed non-trivial
  (hundreds of differing tensors per pair) before trusting any of its numbers.
- Uncertainty-method analysis (`run_uncertainty_analysis.py`) and the MC-Dropout-specific
  comparison (`run_mcdropout_analysis.py`, new) both re-run against the complete 480-run
  native grid (240 YOLOv8s + 240 YOLOv8m) plus the 60-run MC-Dropout grid.
- Temperature scaling / split conformal, both architectures: complete. `recover_inner_val.py`
  (inference-only against archived checkpoints, no training) ran to completion for all 240
  YOLOv8s checkpoints locally on CPU, and for all 240 YOLOv8m checkpoints on a Kaggle GPU
  kernel (`study/kaggle/innerval_kernel/`, switched to GPU partway through after the local
  CPU run proved too slow for 240 checkpoints -- same deterministic inner-val split either
  way, verified by checkpoint/dataset identity before trusting its output). This status block
  is now fully final -- every number below is complete.
- Test-time-augmentation variance is the one "Uncertainty methods compared" item from Phase 2
  still genuinely not started (no scope/budget decision made on it yet).

Implementation, all in `study/src/`:
- `recover_inner_val.py` -- the original `train_eval_run.py` computed tau on an inner-val
  split (20% of each fold's training sequences, via `random.Random(seed).shuffle`) but only
  kept the derived tau/Youden-J, discarding the raw (confidence, IoU) pairs. Temperature
  scaling and split-conformal calibration both need to be *fit* on that same inner-val set
  (never the held-out test sequence), so this script reconstructs the exact deterministic
  split and reruns inference (not training) against the already-archived checkpoints --
  CPU-only, ~90 min for all 240 checkpoints, no GPU/Kaggle involved.
- `run_uncertainty_analysis.py` -- computes native confidence, temperature-scaled
  calibration, split conformal (sequence-grouped calibration, empirical coverage on test),
  and deep ensemble (5 seeds) metrics per PREREG's "Uncertainty methods compared" list.
  **Deep-ensemble design decision** (the pre-reg's one-line description doesn't specify
  this): box coordinates were never persisted per-seed (only each seed's single
  highest-confidence box's scalar confidence+IoU), so true weighted-box-fusion ensembling
  isn't reconstructable without re-inference. Used instead: ensemble confidence = mean of
  the 5 seeds' confidence; ensemble's "final" IoU = the IoU of whichever seed had the
  *highest* confidence on that image (confidence-weighted box selection). Fully
  reproducible from already-archived data, no new inference needed.
- `run_mcdropout_analysis.py` -- compares each MC-Dropout cell's own mean-of-10-passes
  confidence, its deterministic (dropout-disabled) single pass, and -variance-as-score,
  against the native single-pass confidence from the matching (dataset, held_out, seed)
  lambda=0.0 YOLOv8s checkpoint. Read-only over already-archived result JSONs, same as
  `run_uncertainty_analysis.py` -- no new inference.
- `run_statistics.py` -- cluster bootstrap by held-out sequence (resample sequences with
  replacement, pool each resampled sequence's seed-level paired differences, 10000
  resamples) + plain Wilcoxon signed-rank on the same paired differences. Both are reported
  together specifically because they can disagree, and that disagreement is itself
  informative: Wilcoxon on all seed-level observations treats them as independent, while
  the cluster bootstrap respects that observations from the same held-out sequence are
  correlated. Where they disagree, the cluster-bootstrap CI (not the Wilcoxon p-value) is
  the trustworthy one, since it's what PREREG's "resampled by sequence, not by image" rule
  was written to enforce. Five comparisons: label-smoothing effect, ensembling effect, and
  temperature-scaling effect (each computed separately per architecture so a YOLOv8s and
  YOLOv8m run sharing the same dataset/held-out/seed/lambda never collide), plus the two new
  architecture-effect and MC-Dropout-effect comparisons.

**Headline findings (`study/results/statistics_report.json`, `uncertainty_analysis*.{json,csv}`,
`mcdropout_analysis*.{json,csv}`):**
- Label-smoothing lambda has **no significant effect** on the primary AUROC metric in either
  dataset, **on either architecture**, at any of lambda in {0.05, 0.1, 0.2} vs. the lambda=0
  baseline (every cluster-bootstrap 95% CI straddles 0, all four YOLOv8m comparisons included
  -- largest |mean diff| = 0.029 on OpenCAS/YOLOv8m, 0.023 on EndoVis/YOLOv8m). This directly
  contradicts the old (retracted) manuscript's central claim that label smoothing improves
  uncertainty calibration -- per the Commitment below, the claim is changed, not this result.
  The null result reproduces across both architectures, which strengthens it: this isn't an
  artifact of YOLOv8s specifically.
- Deep ensembling (5 seeds) **significantly improves AUROC on EndoVis on both architectures**
  (YOLOv8s: mean +0.054, 95% CI [0.025, 0.081], Wilcoxon p=0.00026; YOLOv8m: mean +0.055, 95%
  CI [0.033, 0.075], p=1.5e-6) but **not on OpenCAS on either architecture** (YOLOv8s: mean
  -0.029, CI crosses 0, p=0.94; YOLOv8m: mean -0.036, CI crosses 0, p=0.40) -- plausibly because
  OpenCAS's much smaller held-out test sets (~24-40 images/fold) give ensembling less signal to
  average over, consistent across both model sizes.
- **New: architecture effect.** Switching the backbone from YOLOv8s to YOLOv8m, at
  lambda=0.0, has **no significant effect on EndoVis** (mean diff -0.015, 95% CI
  [-0.045, 0.027], p=0.67) but **significantly *hurts* AUROC on OpenCAS** (mean diff -0.050,
  95% CI [-0.088, -0.014], p=0.033) -- the larger backbone does not help error-detection AUROC
  on this task, and on the smaller dataset it measurably underperforms the smaller model,
  plausibly overfitting OpenCAS's much smaller per-fold training set (~96 images) relative to
  its own capacity.
- **New: MC-Dropout.** Comparing MC-Dropout's own mean-of-10-stochastic-passes confidence
  against the native single-pass confidence from the matching lambda=0.0 YOLOv8s checkpoint
  shows **no significant difference on either dataset** (EndoVis: mean diff -0.018, 95% CI
  [-0.072, 0.042], p=0.83; OpenCAS: mean diff +0.003, 95% CI [-0.062, 0.051], p=0.73).
  Critically, MC-Dropout's *variance* across the 10 stochastic passes -- the genuinely new
  signal this method provides, which a single deterministic pass cannot produce at all -- is
  **a weak error detector on its own**, averaging close to chance (AUROC range ~0.36-0.59
  across all 12 dataset x held-out groups in `mcdropout_analysis_summary.csv`, chance=0.5).
  MC-Dropout's practical value here, if any, is from the averaging-over-stochastic-passes
  effect on confidence itself (which is statistically indistinguishable from native), not from
  its variance signal.
- Temperature scaling's effect on ECE, **for YOLOv8s**, is genuinely ambiguous once
  sequence-clustering is respected: naive (non-clustered) Wilcoxon reports significance for
  both datasets, but the cluster-bootstrap-by-sequence CI straddles 0 for both (EndoVis: mean
  +0.025 [-0.014, 0.059]; OpenCAS: mean **-0.026** [-0.062, 0.011], i.e. calibration got
  *worse* on average, not better, plausibly due to OpenCAS's tiny ~24-image inner-val
  calibration set overfitting the single temperature parameter). This Wilcoxon/bootstrap
  disagreement is the clearest concrete example in this project of why the sequence-level
  resampling rule exists. **For YOLOv8m, the picture is different and much stronger:** on
  EndoVis the same bootstrap-CI-crosses-0-but-Wilcoxon-significant pattern repeats (mean
  +0.028 [-0.027, 0.073], Wilcoxon p=5.2e-5), but **on OpenCAS, temperature scaling
  substantially and significantly improves calibration** (mean **+0.107**, 95% CI
  [0.072, 0.143], Wilcoxon p=2.6e-12) -- the cluster-bootstrap CI does *not* cross 0, unlike
  every other dataset/architecture combination in this analysis. This is the one case where
  temperature scaling's benefit survives sequence-level clustering, and it only appears on the
  larger backbone -- plausibly because YOLOv8m's lower native calibration quality on OpenCAS
  (see the architecture-effect finding above) leaves more genuine miscalibration for a single
  temperature parameter to correct, rather than the correction being swamped by per-sequence
  noise the way it is for YOLOv8s's already-closer-to-calibrated native confidence.
  (`recover_inner_val.py`'s 240 YOLOv8m inner-val sets were reconstructed on a Kaggle GPU
  kernel rather than locally on CPU, at the author's direction, after the local CPU run proved
  too slow; same deterministic split/no-held-out-sequence-touched procedure either way.)
- Split-conformal empirical coverage at the nominal 90% target averages 82.7% (std 11.8%,
  range 48-100%) across all 240 YOLOv8s runs, and **80.5%** (std 13.8%, range 37.5-100%)
  across all 240 YOLOv8m runs -- undercoverage on both architectures, consistent with real
  distribution shift between each fold's inner-val calibration set and its truly held-out
  test sequence.

## Commitment

If any result under this protocol contradicts a claim in the old manuscript, the claim is
changed, not the result. No number in the eventual paper will be hand-typed; every number
is written by code to a results JSON/CSV in `study/results/`, and tables/figures are
generated from those files.
