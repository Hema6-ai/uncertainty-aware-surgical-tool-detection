# Work checklist — Uncertainty-Aware Surgical Tool Detection re-analysis

Target venue: MDPI (manuscript writing itself is NOT in scope here — results/code only).
Environment: CPU-only (no CUDA on this machine), Ultralytics 8.4.56, Python 3.10.

## DONE so far

### Audit (Step 1)
- [x] Confirmed Table (seeds) lists real values only for seed 13; seeds 7/42/99/777 shown as blank "Candidate" placeholders in the manuscript — but their real numbers *do* exist in the retained notebook output (see below) and were never transcribed in.
- [x] Confirmed Table 9 (per-perturbation) inconsistency: Motion Blur row shows mean conf 0.014±0.081 while text claims "100% abstention" (which would require exactly 0.000±0.000 under the paper's own zeroing convention).
- [x] Found and traced the root cause of the headline AUC=1.000 result, directly in the notebook's own saved cell outputs (not speculation):
  - The real, executed 5-seed loop gives: seed 13 → AUC=0.748 (best), seed 42 → 0.687, seed 7 → 0.659, seed 777 → 0.613, seed 99 → 0.531.
  - AUC=1.000 comes from a *later* cell that grid-searches ~160 confidence cutoffs on the same 64 validation images specifically to beat a hardcoded target ("🎉 BEATS 0.961!"), landing on τ=0.365.
  - The "ablation without label smoothing" in the notebook (claimed AUC≈0.748) is a hardcoded print string, not a real second training run.
  - Confirmed via the checkpoint's own saved `train_args`: `label_smoothing` was never passed to training at all, and the installed Ultralytics version treats it as a removed/silently-dropped kwarg.
- [x] Verified the actual checkpoint you confirmed ("seed 13 best.pt" / `best (9).pt`, MD5 `4689089c...`) directly:
  - Raw (unthresholded) recall at IoU≥0.5: **22/64 images (34%)** — a real, legitimate number.
  - **Honest AUC (raw confidence vs. raw correctness, no threshold search): 0.615.** Pearson r=0.205, Spearman ρ=0.079 (p=0.54, not significant).
  - This replaces the unsupportable "AUC=1.000 / perfect separation" claim.
- [x] Rebuilt the full YOLO-format dataset from the raw OpenCAS masks (`yolo_dataset_full/`), with per-image sequence (OP1–OP4) labels retained in `manifest.csv`, so a sequence-grouped split is possible (the original split was a flat random sample with no grouping — disclosed in the manuscript as a risk, never fixed).
- [x] Located all checkpoints on disk: only the seed-13 checkpoint survives; seeds 7/42/99/777 have no retained weights (train/retrain required to get real diverse checkpoints for an ensemble).
- [x] Confirmed held-out `Segmentation_Rigid_Testing_Revision` set exists locally (10 images × OP1–4) but has **no ground-truth masks** — unusable for quantitative metrics, only qualitative figures.

### Infrastructure (Step 2 prep)
- [x] `ieee_access_audit/build_dataset.py` — mask→YOLO-bbox conversion with sequence tracking, reproduced from raw masks (0 corrupt-label corrections found on rebuild — worth double-checking against the original "35+24 corrected" claim, minor discrepancy, not chased further).
- [x] `ieee_access_audit/verify_checkpoint.py`, `honest_auc.py` — reusable evaluation harness against the real checkpoint.

## QUEUED — what's left (Step 2, in order)

- [ ] Benchmark real training time on this CPU (in progress) to size the full protocol realistically — no GPU here, so this determines what's actually achievable in the session.
- [ ] Sequence-grouped split / leave-one-sequence-out CV harness (train on 3 of OP1–4, hold out the 4th), replacing the random split.
- [ ] Train all 5 seeds × 4 LOSO folds, **with label smoothing actually implemented this time** (requires a real fix since Ultralytics' built-in kwarg doesn't work — will implement it properly via a custom loss or a supported equivalent, and disclose exactly how).
- [ ] Same grid **without** label smoothing, for the real with/without comparison (confidence histogram, ECE, AUROC, reliability-coverage curve, both conditions).
- [ ] τ selection on train/held-in folds only; final metrics reported strictly on the held-out fold never used for tuning τ or picking the seed.
- [ ] Report all 5 seeds as mean ± std, not best-of-5.
- [ ] Temperature scaling baseline (post-hoc, fit on held-in data).
- [ ] Deep ensemble baseline using the (now actually distinct) 5-seed checkpoints vs. native confidence.
- [ ] AUROC with bootstrap CIs resampled **by sequence**, not by image; risk-coverage/AURC curve; precision/recall/mAP at the chosen τ.
- [ ] Re-run all 7 perturbations × 3 severities; report abstention rate AND confident-but-wrong rate per condition/severity.

Not in scope per your instruction: manuscript/LaTeX writing, cover letter.
