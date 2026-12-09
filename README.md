> **⚠️ This repository also contains a retracted prior submission.** Everything at the
> repository root (`uncertainty_aware_surgical_tool_detection.ipynb`, `best.pt`, `figures/`)
> and in [`audit/`](audit/) relates to an **earlier, unpublished submission whose headline
> results were fabricated or unsupported**: a grid-searched AUC=1.000 presented as a
> threshold-free result, a label-smoothing effect that was never actually applied, and 4 of 5
> claimed seed checkpoints missing entirely. The full forensic trail is in
> [`audit/CHECKLIST.md`](audit/CHECKLIST.md). **None of that work is reused in the current
> submission.** The corrected study is entirely in [`study/`](study/): new data splits
> (strictly sequence-grouped), new training code, new evaluation code, a primary metric
> locked in `study/PREREG.md` before any training run, and a written commitment that any
> result contradicting the old manuscript's claims replaces the claim, not the result. See
> [`CHANGELOG.md`](CHANGELOG.md) for the full narrative of what changed and why.

# Uncertainty Quantification for YOLO-Based Surgical Tool Detection

A sequence-grouped evaluation, under a pre-specified analysis protocol, of whether a YOLOv8
detector's own confidence score can serve as a usable signal of its own unreliability for
laparoscopic surgical instrument detection — with mostly negative results, reported as such.

**Paper:** "Uncertainty Quantification for YOLO-Based Surgical Tool Detection: A
Sequence-Grouped Evaluation with a Pre-Specified Analysis Protocol and Mostly Negative
Results" — submitted to *MDPI Journal of Imaging* (under review; not yet published).

**Authors:** P. Hema, Sakthi Swarrup J — Indian Institute of Information Technology Sri City,
Sri City, Andhra Pradesh, India.

## Abstract

> Confidence-based failure detection is attractive for computer-assisted surgery: an
> overconfident wrong detection is more dangerous than one flagged as uncertain. An earlier
> unpublished version of this work reported near-perfect error detection for YOLO-based tool
> detection, but that came from tuning a confidence threshold on the same data used to report
> it. We re-evaluate six uncertainty-quantification methods for YOLOv8s/YOLOv8m on two
> laparoscopic datasets (OpenCAS, 4 sequences; EndoVis 2017, 8 sequences), with
> threshold-free AUROC and Holm-Bonferroni correction across 46 comparisons; 14 survive under
> the datasets' merged-instrument box label. That label is lenient enough that a full-frame
> prediction alone scores IoU ≥ 0.5 on 62.6% of EndoVis frames and 23.75% of OpenCAS frames,
> so we re-scored all 30,120 predictions against individual-instrument boxes. Under this
> any-instrument definition, EndoVis/YOLOv8s error detection falls to near chance (mean AUROC
> 0.548), and 4 of the 14 merged-box findings, including ensembling's EndoVis benefit, do not
> hold. Cross-dataset shift, most perturbations, a temperature-scaling calibration gain, and a
> Monte Carlo Dropout/test-time-augmentation variance contrast hold under both definitions;
> label smoothing and architecture choice stay null. Most uncertainty-quantification
> techniques tested do not improve error detection at this scale; we report this as a
> cautionary evaluation.

## Research problem

A surgical object detector that is confidently wrong is more dangerous than one that is
uncertain and says so. This study asks a narrow, falsifiable question: for a standard
YOLOv8 detector on laparoscopic instrument data, does its native confidence score (or one of
five common alternatives — temperature scaling, deep ensembling, Monte Carlo Dropout,
test-time augmentation, split-conformal prediction) reliably distinguish correct detections
from incorrect ones, under a protocol that cannot leak evaluation information back into the
reported number?

## Main contributions

1. A fully pre-specified, sequence-grouped evaluation protocol (`study/PREREG.md`, locked
   before training) for confidence-based error detection in surgical tool detection, built
   specifically to foreclose the evaluation-leakage error found in an earlier, unpublished
   version of this work (see the retraction notice above and `CHANGELOG.md`).
2. A 46-comparison, Holm-Bonferroni-corrected statistical audit of six uncertainty methods
   across two architectures (YOLOv8s, YOLOv8m), two datasets, four label-smoothing strengths,
   six synthetic perturbation types at three severities, and genuine cross-dataset
   distribution shift — of which 14 comparisons survive full correction.
3. A quantified demonstration that both datasets' merged (all-instrument) ground-truth box
   convention is lenient enough that a trivial full-frame prediction alone scores as "correct"
   on 62.6% of EndoVis frames and 23.75% of OpenCAS frames, and a full re-certification of all
   46 comparisons under an alternative any-instrument correctness definition, reported as a
   finding-by-finding concordance table.

## Methodology (as reported in the manuscript)

- **Datasets:** OpenCAS (4 operative sequences) and EndoVis 2017 (8 sequences), laparoscopic
  instrument-detection frames with bounding-box annotations.
- **Splitting:** strictly sequence-grouped — no frame from any sequence appears in more than
  one split under any condition (`study/manuscript/main.tex`, Section "Splitting").
- **Training:** YOLOv8s and YOLOv8m, label smoothing at four strengths (λ ∈ {0, 0.05, 0.1,
  0.2}), 5 seeds per cell, no best-seed selection (Section "Training").
- **Uncertainty methods compared:** native confidence, temperature scaling, deep ensembling
  (5 seeds), Monte Carlo Dropout, test-time augmentation, split-conformal prediction (Section
  "Uncertainty Methods Compared").
- **Robustness evaluation:** six synthetic perturbation types (Blur, Noise, Occlusion,
  Illumination, Smoke, Motion Blur) at three severities each, plus genuine cross-dataset
  distribution shift (train on one dataset, evaluate on the other) (Section "Robustness
  Evaluation").
- **Statistics:** threshold-free error-detection AUROC as the primary metric, sequence-level
  cluster-bootstrap confidence intervals (10,000 resamples), Holm-Bonferroni correction across
  the full pre-specified 46-comparison family (Section "Statistics").
- **Sensitivity analysis:** every prediction additionally re-scored against the
  best-matching individual-instrument box (rather than the datasets' native merged-box
  ground truth) as a sensitivity check on an already-trained model's predictions — not an
  alternative training target — with the entire 46-comparison family recomputed under this
  definition using the identical statistical protocol (Section "Per-Instrument Sensitivity
  Check").

## Repository structure

```
.
├── README.md                     this file
├── CHANGELOG.md                  what changed and why, from the retracted submission onward
├── LICENSE                       MIT
├── requirements.txt
├── CITATION.cff
│
├── study/                        the corrected study (see study/README.md)
│   ├── PREREG.md                 pre-registered protocol
│   ├── RESULTS.md                auto-generated results report
│   ├── src/                      all pipeline code
│   ├── results/                  final result JSON/CSV files (large raw archives excluded;
│   │                             see study/README.md)
│   ├── manuscript/                LaTeX source, compiled PDFs, tables, figures
│   └── kaggle_upload/             Kaggle kernel scripts used for GPU-side re-inference
│
├── audit/                        forensic audit trail that led to the retraction
│
├── uncertainty_aware_surgical_tool_detection.ipynb   legacy, retracted notebook
├── figures/                       legacy, retracted figures
└── best.pt                        [removed — see note below]
```

## Dataset access

Neither dataset is redistributed in this repository.

- **OpenCAS**: obtain from its original source and point the dataset-build scripts
  (`study/src/build_dataset.py`) at your local copy.
- **EndoVis 2017** (Robotic Instrument Segmentation Challenge, Allan et al. 2019,
  arXiv:1902.06426): obtain from the official, registration-gated challenge release. This
  study's own development used two public Kaggle mirrors whose redistribution licence could
  not be confirmed (see `study/manuscript/NEEDS-HUMAN.md` item 5) — **do not** re-source the
  data from those mirrors; use the official release instead.

## Environment and installation

```bash
git clone https://github.com/Hema6-ai/uncertainty-aware-surgical-tool-detection.git
cd uncertainty-aware-surgical-tool-detection
pip install -r requirements.txt
```

Core dependencies: `ultralytics`, `torch`, `opencv-python-headless`, `scikit-learn`, `scipy`,
`matplotlib`, `seaborn`, `pandas`, `numpy`, `albumentations`, `kaggle` (only needed for the
Kaggle-kernel reproducibility scripts in `study/kaggle_upload/`). A CUDA-capable GPU is
strongly recommended for training and MC-Dropout/perturbation inference; the statistical
analysis and figure/table generation scripts are CPU-only.

## Reproducing the paper's results

See [`study/README.md`](study/README.md) for the full, step-by-step reproduction guide
(dataset preparation, training grid, analysis scripts, and what is/isn't included directly in
this repository due to size). In brief:

| What | Script(s) | Requires |
|---|---|---|
| Dataset splits | `study/src/build_dataset*.py` | Local copy of OpenCAS/EndoVis |
| Training grid (480 native + 60 MC-Dropout runs) | `study/src/train_eval_run.py` | GPU |
| Core statistics (46-comparison family, merged box) | `study/src/run_statistics.py`, `run_corrected_statistics.py` | Trained checkpoints |
| Uncertainty-method analysis | `study/src/run_uncertainty_analysis.py`, `run_mcdropout_analysis.py` | Trained checkpoints |
| Cross-dataset shift, perturbations, TTA | `study/src/gapfill_eval.py`, `study/kaggle_upload/run_instrument_sensitivity_kaggle.py` | Trained checkpoints |
| Any-instrument sensitivity + full recertification | `study/src/run_sensitivity_local_cpu.py`, `run_full_recertification.py`, `build_concordance_table.py` | Trained checkpoints |
| Manuscript tables/figures/supplementary | `study/src/generate_manuscript_tables.py`, `generate_supplementary.py` | All of the above |
| Results report | `study/src/generate_results_report.py` | All of the above |

## Expected outputs

Each analysis script writes one or more JSON/CSV files to `study/results/`; the versions
produced during this study (with large raw per-prediction archives and raw per-checkpoint
training logs excluded — see `study/README.md`) are included directly in this repository, so
`study/RESULTS.md` and the manuscript's tables/figures can be inspected without re-running
anything.

## Distinguishing reported vs. reproduced results

- **Results reported in the paper**: every number in `study/manuscript/main.tex` and
  `study/manuscript/supplementary.tex` is generated by the scripts above from the JSON/CSV
  files included in `study/results/`; this is the full, final evidence chain for the
  submission.
- **Results independently reproduced in this session**: none. This repository publication
  pass organized and documented the existing, already-completed study; it did not re-run the
  training grid or statistical analysis from a clean environment. `study/README.md` states
  which scripts were actually executed during the study itself (per `study/PREREG.md` and
  `study/RESULTS.md`).
- **Results requiring external resources**: the 480 trained checkpoints (+60 MC-Dropout) and
  the two large per-prediction archive files (`sensitivity_results.json`,
  `gapfill_sensitivity_results.json`) are not included directly in this repository (tens of
  GB combined); they require either re-training/re-inference from the scripts above or the
  Zenodo snapshot referenced in the manuscript's Data Availability statement (pending — see
  `study/manuscript/NEEDS-HUMAN.md` item 4).

## Computational requirements

The native training grid is 480 runs (2 datasets × 2 architectures × 4 label-smoothing values
× 5 seeds × held-out sequences) plus 60 MC-Dropout runs; this study ran the bulk of this
compute on Kaggle's free GPU tier across multiple kernels (see `study/kaggle_upload/` for the
kernel scripts actually used). A full from-scratch reproduction should be expected to take
on the order of tens of GPU-hours.

## Reproducibility and random seeds

Five training seeds (7, 13, 42, 99, 777) per cell; statistical resampling seed fixed at
`RNG_SEED=20261118` with `N_BOOTSTRAP=10000` for the cluster bootstrap by held-out sequence.
See `study/PREREG.md` for the complete, timestamped protocol record.

## Limitations

Stated in full in the manuscript's Limitations section; briefly: OpenCAS contributes only 4
independent held-out sequences and EndoVis 8, so every cluster-bootstrap interval in this
study is built from a small number of clusters; the merged (all-instrument) ground-truth box
convention used by both datasets is demonstrably lenient, addressed directly via the
any-instrument sensitivity analysis described above but not eliminated; the six synthetic
perturbation types are deterministic approximations of real-world nuisance variation, not
validated against real intraoperative footage; this study evaluates offline error-detection
quality only, with no latency, throughput, or human-factors evaluation.

## Ethical and data usage considerations

This study uses only publicly available, previously collected and de-identified surgical
video datasets (OpenCAS, EndoVis 2017); no human subjects were recruited and no new clinical
data were collected. See "Dataset access" above for an open licence-provenance question on the
specific EndoVis mirrors used during development.

## Citation

See [`CITATION.cff`](CITATION.cff). The manuscript is currently under review; citation details
(journal, volume, DOI) will be added once published — in the meantime, cite this repository
directly.

## License

MIT — see [`LICENSE`](LICENSE). This licenses the code in this repository; it does not grant
any rights to the OpenCAS or EndoVis datasets, which are not included here (see "Dataset
access").

## Note on the retracted prior submission's checkpoint

The `best.pt` checkpoint previously committed to this repository (the retracted submission's
single surviving seed-13 checkpoint) has been removed from the working tree as part of this
publication pass, since its reported results are retracted and no longer represent this
paper's claims; it remains recoverable from this repository's git history if needed for audit
purposes. The notebook and figures that reference it remain, clearly marked, as the historical
record described in the retraction notice above.
